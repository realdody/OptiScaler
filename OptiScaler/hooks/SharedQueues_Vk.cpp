#include "pch.h"
#include "SharedQueues_Vk.h"

#include "Vulkan_Hooks.h"

#include <detours/detours.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace
{
// A submit that is still held back after this goes to the driver anyway. Happens when the thread that's held back is
// the one that would submit the signal.
constexpr auto HoldTimeout = std::chrono::milliseconds(100);

// vkSignalSemaphore and signals from outside the device are only seen in the semaphore's value
constexpr auto HoldPollInterval = std::chrono::milliseconds(1);

struct Wait
{
    VkSemaphore semaphore = VK_NULL_HANDLE;
    uint64_t value = 0;

    // Of a binary semaphore, the batch that signals it. 0 when that one was resolved already.
    uint64_t producer = 0;
};

struct Signal
{
    VkSemaphore semaphore = VK_NULL_HANDLE;
    uint64_t value = 0;
};

struct Batch
{
    uint64_t id = 0;
    std::vector<Wait> waits;
    std::vector<Signal> signals;
};

using Clock = std::chrono::steady_clock;

std::atomic_bool _active = false;
VkDevice _device = VK_NULL_HANDLE;
std::vector<SharedQueues_Vk::Alias> _aliases;
PFN_vkGetSemaphoreCounterValue _getCounterValue = nullptr;

// Only changed while the device has no other users. A thread locks _mutex never before one of these.
std::map<VkQueue, std::recursive_mutex> _sharedQueues;

// Protects everything below.
// A batch is resolved when all it waits for, and all before it on its queue, will finish without another submit.
std::mutex _mutex;
std::condition_variable _changed;
std::unordered_map<VkQueue, std::deque<Batch>> _unresolved; // In submit order
std::unordered_set<uint64_t> _unresolvedIds;                // The same batches
std::unordered_map<VkSemaphore, uint64_t> _timelines;       // Highest value a resolved batch signals
std::unordered_map<VkSemaphore, uint64_t> _binaryProducers; // Unresolved batch that signals it last
uint64_t _lastBatchId = 0;
uint32_t _timeouts = 0;

// Detoured once for the process
PFN_vkQueueSubmit o_QueueSubmit = nullptr;
PFN_vkQueueSubmit2 o_QueueSubmit2 = nullptr;
PFN_vkQueueSubmit2 o_QueueSubmit2KHR = nullptr;
PFN_vkQueueBindSparse o_QueueBindSparse = nullptr;
PFN_vkQueueWaitIdle o_QueueWaitIdle = nullptr;
PFN_vkDeviceWaitIdle o_DeviceWaitIdle = nullptr;
PFN_vkCreateSemaphore o_CreateSemaphore = nullptr;
PFN_vkDestroySemaphore o_DestroySemaphore = nullptr;

template <typename T> const T* FindStruct(const void* chain, VkStructureType type)
{
    for (auto next = (const VkBaseInStructure*) chain; next != nullptr; next = next->pNext)
    {
        if (next->sType == type)
            return (const T*) next;
    }

    return nullptr;
}

std::vector<Batch> ToBatches(uint32_t count, const VkSubmitInfo* submits)
{
    std::vector<Batch> batches(count);

    for (uint32_t i = 0; i < count; i++)
    {
        const auto& submit = submits[i];
        const auto* values =
            FindStruct<VkTimelineSemaphoreSubmitInfo>(submit.pNext, VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO);

        for (uint32_t s = 0; s < submit.waitSemaphoreCount; s++)
        {
            const bool hasValue =
                values != nullptr && values->pWaitSemaphoreValues != nullptr && s < values->waitSemaphoreValueCount;
            batches[i].waits.push_back({ submit.pWaitSemaphores[s], hasValue ? values->pWaitSemaphoreValues[s] : 0 });
        }

        for (uint32_t s = 0; s < submit.signalSemaphoreCount; s++)
        {
            const bool hasValue =
                values != nullptr && values->pSignalSemaphoreValues != nullptr && s < values->signalSemaphoreValueCount;
            batches[i].signals.push_back(
                { submit.pSignalSemaphores[s], hasValue ? values->pSignalSemaphoreValues[s] : 0 });
        }
    }

    return batches;
}

std::vector<Batch> ToBatches(uint32_t count, const VkSubmitInfo2* submits)
{
    std::vector<Batch> batches(count);

    for (uint32_t i = 0; i < count; i++)
    {
        const auto& submit = submits[i];

        for (uint32_t s = 0; s < submit.waitSemaphoreInfoCount; s++)
            batches[i].waits.push_back(
                { submit.pWaitSemaphoreInfos[s].semaphore, submit.pWaitSemaphoreInfos[s].value });

        for (uint32_t s = 0; s < submit.signalSemaphoreInfoCount; s++)
        {
            batches[i].signals.push_back(
                { submit.pSignalSemaphoreInfos[s].semaphore, submit.pSignalSemaphoreInfos[s].value });
        }
    }

    return batches;
}

// The functions with Locked need _mutex

uint64_t BinaryProducerLocked(VkSemaphore semaphore)
{
    auto it = _binaryProducers.find(semaphore);
    return it != _binaryProducers.end() ? it->second : 0;
}

bool IsResolvedLocked(const Wait& wait)
{
    auto timeline = _timelines.find(wait.semaphore);

    if (timeline == _timelines.end())
        return wait.producer == 0 || !_unresolvedIds.contains(wait.producer);

    if (timeline->second >= wait.value)
        return true;

    uint64_t value = 0;

    if (_getCounterValue(_device, wait.semaphore, &value) != VK_SUCCESS)
        return true; // Lost device, nothing is worth waiting for

    timeline->second = (std::max) (timeline->second, value);
    return value >= wait.value;
}

void AdvanceLocked()
{
    bool resolvedAny = false;
    bool again = true;

    while (again)
    {
        again = false;

        for (auto& [queue, batches] : _unresolved)
        {
            while (!batches.empty() && std::ranges::all_of(batches.front().waits, IsResolvedLocked))
            {
                const auto& batch = batches.front();

                for (const auto& signal : batch.signals)
                {
                    if (auto it = _timelines.find(signal.semaphore); it != _timelines.end())
                        it->second = (std::max) (it->second, signal.value);
                    else if (BinaryProducerLocked(signal.semaphore) == batch.id)
                        _binaryProducers.erase(signal.semaphore);
                }

                _unresolvedIds.erase(batch.id);
                batches.pop_front();
                again = true;
                resolvedAny = true;
            }
        }
    }

    if (resolvedAny)
        _changed.notify_all();
}

// The batches would be resolved on a queue without unresolved ones
bool CanResolveLocked(const std::vector<Batch>& batches)
{
    std::vector<Signal> signaled;

    for (const auto& batch : batches)
    {
        for (auto wait : batch.waits)
        {
            const bool timeline = _timelines.contains(wait.semaphore);

            // By an earlier batch of the same submit
            if (std::ranges::any_of(
                    signaled, [&](const Signal& signal)
                    { return signal.semaphore == wait.semaphore && (!timeline || signal.value >= wait.value); }))
            {
                continue;
            }

            wait.producer = BinaryProducerLocked(wait.semaphore);

            if (!IsResolvedLocked(wait))
                return false;
        }

        signaled.insert(signaled.end(), batch.signals.begin(), batch.signals.end());
    }

    return true;
}

// Polls ready with _mutex held until it's true or the time is up
template <typename T> void Hold(const char* name, T&& ready)
{
    std::unique_lock lock(_mutex);
    const auto deadline = Clock::now() + HoldTimeout;

    AdvanceLocked();

    while (!ready())
    {
        if (Clock::now() >= deadline)
        {
            if (++_timeouts <= 10)
                LOG_WARN("{} waits for something that wasn't submitted in time, continuing", name);

            return;
        }

        _changed.wait_for(lock, HoldPollInterval);
        AdvanceLocked();
    }
}

// After the driver has them
void Record(VkQueue queue, std::vector<Batch> batches)
{
    std::scoped_lock lock(_mutex);
    auto& unresolved = _unresolved[queue];

    for (auto& batch : batches)
    {
        batch.id = ++_lastBatchId;

        for (auto& wait : batch.waits)
            wait.producer = BinaryProducerLocked(wait.semaphore);

        for (const auto& signal : batch.signals)
        {
            if (!_timelines.contains(signal.semaphore))
                _binaryProducers[signal.semaphore] = batch.id;
        }

        _unresolvedIds.insert(batch.id);
        unresolved.push_back(std::move(batch));
    }

    AdvanceLocked();
}

std::recursive_mutex* SharedQueueMutex(VkQueue queue)
{
    auto it = _sharedQueues.find(queue);
    return it != _sharedQueues.end() ? &it->second : nullptr;
}

template <typename T>
VkResult Submit(const char* name, VkResult(VKAPI_PTR* submit)(VkQueue, uint32_t, const T*, VkFence), VkQueue queue,
                uint32_t count, const T* submits, VkFence fence)
{
    if (!_active)
        return submit(queue, count, submits, fence);

    auto batches = ToBatches(submits != nullptr ? count : 0, submits);
    std::unique_lock<std::recursive_mutex> queueLock;

    if (auto mutex = SharedQueueMutex(queue); mutex != nullptr)
    {
        // Not with the lock, what it waits for can come to the same queue
        Hold(name, [&] { return CanResolveLocked(batches); });
        queueLock = std::unique_lock(*mutex);
    }

    const auto result = submit(queue, count, submits, fence);

    if (result == VK_SUCCESS)
        Record(queue, std::move(batches));

    return result;
}

VkResult VKAPI_CALL hkQueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo* submits, VkFence fence)
{
    return Submit("vkQueueSubmit", o_QueueSubmit, queue, count, submits, fence);
}

VkResult VKAPI_CALL hkQueueSubmit2(VkQueue queue, uint32_t count, const VkSubmitInfo2* submits, VkFence fence)
{
    return Submit("vkQueueSubmit2", o_QueueSubmit2, queue, count, submits, fence);
}

VkResult VKAPI_CALL hkQueueSubmit2KHR(VkQueue queue, uint32_t count, const VkSubmitInfo2* submits, VkFence fence)
{
    return Submit("vkQueueSubmit2KHR", o_QueueSubmit2KHR, queue, count, submits, fence);
}

// ponytail: its semaphores aren't tracked, a sparse bind that waits for a later submit to the same shared queue hangs
VkResult VKAPI_CALL hkQueueBindSparse(VkQueue queue, uint32_t count, const VkBindSparseInfo* infos, VkFence fence)
{
    std::unique_lock<std::recursive_mutex> queueLock;

    if (auto mutex = _active ? SharedQueueMutex(queue) : nullptr; mutex != nullptr)
        queueLock = std::unique_lock(*mutex);

    return o_QueueBindSparse(queue, count, infos, fence);
}

// Everything on a shared queue finishes without another submit, so this can keep the others out
VkResult VKAPI_CALL hkQueueWaitIdle(VkQueue queue)
{
    std::unique_lock<std::recursive_mutex> queueLock;

    if (auto mutex = _active ? SharedQueueMutex(queue) : nullptr; mutex != nullptr)
        queueLock = std::unique_lock(*mutex);

    return o_QueueWaitIdle(queue);
}

VkResult VKAPI_CALL hkDeviceWaitIdle(VkDevice device)
{
    if (!_active || device != _device)
        return o_DeviceWaitIdle(device);

    // The other queues can still need a submit to a shared one
    Hold("vkDeviceWaitIdle", [] { return _unresolvedIds.empty(); });

    std::vector<std::unique_lock<std::recursive_mutex>> queueLocks;

    for (auto& [queue, mutex] : _sharedQueues)
        queueLocks.emplace_back(mutex);

    return o_DeviceWaitIdle(device);
}

VkResult VKAPI_CALL hkCreateSemaphore(VkDevice device, const VkSemaphoreCreateInfo* pCreateInfo,
                                      const VkAllocationCallbacks* pAllocator, VkSemaphore* pSemaphore)
{
    const auto result = o_CreateSemaphore(device, pCreateInfo, pAllocator, pSemaphore);

    if (result != VK_SUCCESS || !_active || device != _device)
        return result;

    const auto* type =
        FindStruct<VkSemaphoreTypeCreateInfo>(pCreateInfo->pNext, VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO);

    // Other devices signal exported ones (vkd3d-proton for the DX12 upscalers) without it being seen here. Waiting for
    // their value would be waiting for the GPU, they don't hold back anything.
    const auto* exported =
        FindStruct<VkExportSemaphoreCreateInfo>(pCreateInfo->pNext, VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO);

    if (type != nullptr && type->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE &&
        (exported == nullptr || exported->handleTypes == 0))
    {
        std::scoped_lock lock(_mutex);
        _timelines[*pSemaphore] = type->initialValue;
    }

    return result;
}

void VKAPI_CALL hkDestroySemaphore(VkDevice device, VkSemaphore semaphore, const VkAllocationCallbacks* pAllocator)
{
    // Before the driver can give the handle to a new one. Unresolved batches with it count it as resolved from here on.
    if (_active && device == _device)
    {
        std::scoped_lock lock(_mutex);
        _timelines.erase(semaphore);
        _binaryProducers.erase(semaphore);
    }

    o_DestroySemaphore(device, semaphore, pAllocator);
}

bool HookFunctions(VkDevice device)
{
    // What the driver gave for the hooked functions, another driver's would stay unhooked
    static std::vector<PFN_vkVoidFunction> hooked;

    const char* names[] = { "vkQueueSubmit",   "vkQueueSubmit2",   "vkQueueSubmit2KHR", "vkQueueBindSparse",
                            "vkQueueWaitIdle", "vkDeviceWaitIdle", "vkCreateSemaphore", "vkDestroySemaphore" };

    std::vector<PFN_vkVoidFunction> functions;

    for (const auto* name : names)
        functions.push_back(VulkanHooks::GetDeviceProcAddr(device, name));

    // Only devices with synchronization2 have these, and they can be one function
    if (functions[2] == functions[1])
        functions[2] = nullptr;

    for (size_t i = 0; i < functions.size(); i++)
    {
        if (functions[i] == nullptr && i != 1 && i != 2)
        {
            LOG_ERROR("The device has no {}", names[i]);
            return false;
        }
    }

    if (!hooked.empty())
    {
        // A later device can lack synchronization2, not have one that wasn't hooked
        for (size_t i = 0; i < functions.size(); i++)
        {
            if (functions[i] != nullptr && std::ranges::find(hooked, functions[i]) == hooked.end())
            {
                LOG_ERROR("{} of another driver or device is hooked already", names[i]);
                return false;
            }
        }

        return true;
    }

    PVOID* originals[] = { &(PVOID&) o_QueueSubmit,     &(PVOID&) o_QueueSubmit2,    &(PVOID&) o_QueueSubmit2KHR,
                           &(PVOID&) o_QueueBindSparse, &(PVOID&) o_QueueWaitIdle,   &(PVOID&) o_DeviceWaitIdle,
                           &(PVOID&) o_CreateSemaphore, &(PVOID&) o_DestroySemaphore };
    PVOID hooks[] = { (PVOID) hkQueueSubmit,     (PVOID) hkQueueSubmit2,    (PVOID) hkQueueSubmit2KHR,
                      (PVOID) hkQueueBindSparse, (PVOID) hkQueueWaitIdle,   (PVOID) hkDeviceWaitIdle,
                      (PVOID) hkCreateSemaphore, (PVOID) hkDestroySemaphore };

    DetourTransactionBegin();
    DetourUpdateThread(GetCurrentThread());

    for (size_t i = 0; i < functions.size(); i++)
    {
        *originals[i] = (PVOID) functions[i];

        if (functions[i] != nullptr)
            DetourAttach(originals[i], hooks[i]);
    }

    if (auto error = DetourTransactionCommit(); error != NO_ERROR)
    {
        LOG_ERROR("Can't hook the queue functions: {:X}", (uint32_t) error);
        return false;
    }

    hooked = std::move(functions);
    return true;
}

void Clear()
{
    std::scoped_lock lock(_mutex);

    _active = false;
    _device = VK_NULL_HANDLE;
    _aliases.clear();
    _sharedQueues.clear();
    _unresolved.clear();
    _unresolvedIds.clear();
    _timelines.clear();
    _binaryProducers.clear();
    _timeouts = 0;
}
} // namespace

bool SharedQueues_Vk::Enable(VkDevice device, const std::vector<VkQueue>& sharedQueues, std::vector<Alias> aliases)
{
    Clear();

    _getCounterValue =
        (PFN_vkGetSemaphoreCounterValue) VulkanHooks::GetDeviceProcAddr(device, "vkGetSemaphoreCounterValue");

    if (_getCounterValue == nullptr)
    {
        LOG_ERROR("The device has no vkGetSemaphoreCounterValue");
        return false;
    }

    if (!sharedQueues.empty() && !HookFunctions(device))
        return false;

    std::scoped_lock lock(_mutex);

    for (auto queue : sharedQueues)
        _sharedQueues.try_emplace(queue);

    _device = device;
    _aliases = std::move(aliases);
    _active = !_sharedQueues.empty();

    LOG_INFO("Shared queues: {}", _sharedQueues.size());
    return true;
}

void SharedQueues_Vk::Disable(VkDevice device)
{
    if (device == _device)
        Clear();
}

void VKAPI_CALL SharedQueues_Vk::GetDeviceQueue(VkDevice device, uint32_t family, uint32_t index, VkQueue* pQueue)
{
    if (device == _device)
    {
        for (const auto& alias : _aliases)
        {
            if (alias.family == family && alias.index == index)
            {
                *pQueue = alias.queue;
                return;
            }
        }
    }

    vkGetDeviceQueue(device, family, index, pQueue);
}

VkResult SharedQueues_Vk::Present(PFN_vkQueuePresentKHR present, VkQueue queue, const VkPresentInfoKHR* pPresentInfo)
{
    std::unique_lock<std::recursive_mutex> queueLock;

    if (auto mutex = _active ? SharedQueueMutex(queue) : nullptr; mutex != nullptr)
    {
        std::vector<Batch> batches(1);

        for (uint32_t i = 0; i < pPresentInfo->waitSemaphoreCount; i++)
            batches[0].waits.push_back({ pPresentInfo->pWaitSemaphores[i] });

        Hold("vkQueuePresentKHR", [&] { return CanResolveLocked(batches); });
        queueLock = std::unique_lock(*mutex);
    }

    return present(queue, pPresentInfo);
}
