#pragma once
#include "SysUtils.h"

#include <vulkan/vulkan.h>

#include <vector>

// For the FG output's Streamline on drivers without enough free queues (RADV has 1 graphics and 4 compute ones).
// Several of its queues, or one of them and the game's, are the same VkQueue then. That breaks two things Streamline
// relies on, both are handled here by hooking the device's queue functions:
// - Vulkan wants the calls with a queue synchronized, Streamline submits from its own threads. Shared queues are
// locked.
// - A submit can wait for a semaphore that a later one signals, on the same queue it never gets there. Submits to a
//   shared queue are held back until everything they wait for, directly or not, is on its way to the GPU.
// Nothing is hooked or tracked while no queue is shared.
namespace SharedQueues_Vk
{
// A queue Streamline asks for by family and index, and the one it gets
struct Alias
{
    uint32_t family = 0;
    uint32_t index = 0;
    VkQueue queue = VK_NULL_HANDLE;
};

// Call right after the device's creation, the semaphores created before aren't known. Returns false when the functions
// can't be hooked, the queues must not be shared then.
bool Enable(VkDevice device, const std::vector<VkQueue>& sharedQueues, std::vector<Alias> aliases);

// Before the device is destroyed
void Disable(VkDevice device);

// vkGetDeviceQueue for Streamline, answers with the aliases
void VKAPI_CALL GetDeviceQueue(VkDevice device, uint32_t family, uint32_t index, VkQueue* pQueue);

// Every present that goes to the driver, present is its function
VkResult Present(PFN_vkQueuePresentKHR present, VkQueue queue, const VkPresentInfoKHR* pPresentInfo);
} // namespace SharedQueues_Vk
