/**
 * @file        gpu/graphics_system.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/module.h>
#include <rex/platform.h>
#include <rex/setting.h>
#include <rex/settings_registry.h>
#include <rex/types.h>

namespace rex::gpu {

struct FrameStats {
  f64 frame_time_ms = 0.0; /**< Average time between title frames over the last second. */
  f64 fps = 0.0;
  u64 frame_count = 0; /**< Title frames since launch. */
};

struct GpuDrawInfo {
  u32 packet_address = 0;
  u32 opcode = 0;
  const u32* registers = nullptr;
  u32 register_count = 0;
  u64 bin_mask = 0;
  u64 bin_select = 0;
  bool issued = false;
  u64 vertex_shader_hash = 0;
  u64 pixel_shader_hash = 0;
  const void* vertex_shader_constants = nullptr;
  const void* pixel_shader_constants = nullptr;
  u8 vertex_shader_memexport = 0;
  u8 pixel_shader_memexport = 0;
};
using GpuDrawObserver = void (*)(void* user, const GpuDrawInfo& info);
using OcclusionQueryResolver = bool (*)(void* user, u32 sample_count_address, u64* samples);
using GpuSignalGate = void (*)(void* user);
using GpuSwapObserver = void (*)(void* user, u64 swaps_executed);

struct GammaRamp {
  u32 table[256] = {};
  u32 pwl[128][3] = {};
  u64 version = 0;
};

class REX_GPU_API GraphicsSettings final : public SettingOwner {
 public:
  GraphicsSettings();

  REX_SETTING(
      std::string, driver, "any",
      "Graphics driver within the title's family. Values are d3d12, vulkan, null, none for no "
      "driver in an app that does not require one, or any for d3d12 on Windows and vulkan "
      "elsewhere",
      kStartupOnly);
  REX_SETTING(bool, vsync, true, "Wait for vertical blank when presenting");
  REX_SETTING(f64, frame_limit, 0.0, "Most presents per second, 0 for no limit",
              Range{0.0, 1000.0});
  REX_SETTING(i32, resolution_scale_x, 1, "Draw resolution scale X", Range{1, 8}, kRestart);
  REX_SETTING(i32, resolution_scale_y, 1, "Draw resolution scale Y", Range{1, 8}, kRestart);
  REX_SETTING(i32, anisotropic_override, 3,
              "Anisotropic filtering, -1 for the title's choice, 0 for off, 1 to 5 for 1x to 16x",
              Range{-1, 5});
};

/**
 * Runs the present thread when a driver exists and routes the guest kernel's
 * Vd calls and GPU register accesses to a Xenos driver. With no driver a project that presents
 * itself calls ReportFrame and UISystem::DrawOverlays from its own present.
 */
REX_DECLARE_INTERFACE(IGraphicsSystem, 1)
  virtual GraphicsSettings& GetSettings() = 0;

  virtual bool HasDriver() const = 0;

  /** Returns the name of the selected driver, with any resolved to d3d12 or vulkan, or none. */
  virtual std::string GetDriverName() const = 0;

  /**
   * Counts one title frame, for a project that presents with its own renderer. Any thread.
   */
  virtual void ReportFrame() = 0;

  /** Returns the frame counters. Any thread. The result is a snapshot. */
  virtual FrameStats GetFrameStats() const = 0;

  virtual bool SetDrawObserver(GpuDrawObserver observer, void* user) {
    (void)observer;
    (void)user;
    return false;
  }
  virtual bool SetHostRendering(bool enabled) {
    (void)enabled;
    return false;
  }
  virtual bool SetSignalGate(GpuSignalGate gate, void* user) {
    (void)gate;
    (void)user;
    return false;
  }
  virtual bool SetSwapObserver(GpuSwapObserver observer, void* user) {
    (void)observer;
    (void)user;
    return false;
  }
  virtual bool SetOcclusionQueryResolver(OcclusionQueryResolver resolver, void* user) {
    (void)resolver;
    (void)user;
    return false;
  }
  virtual bool GetGammaRamp(GammaRamp& ramp) const {
    (void)ramp;
    return false;
  }
  virtual bool GetSwapCounts(u64& issued, u64& executed) const {
    (void)issued;
    (void)executed;
    return false;
  }
};

}  // namespace rex::gpu
