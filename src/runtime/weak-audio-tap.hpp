// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <obs.h>
#include <callback/signal.h>
#include <atomic>
#include <exception>

namespace starter::runtime {
// Worker/control lane serializes attach, lock_source and detach. No strong
// source ownership between calls. Keep the tap AND callback context alive
// until detach succeeds: weak expiry alone is not callback quiescence.
// A dying source emits destroy after draining its capture callbacks.
// Call detach before destruction; an incomplete detach requires retry.
class WeakAudioTap {
	static_assert(std::atomic<bool>::is_always_lock_free);
	obs_weak_source_t *source_ = nullptr;
	obs_source_audio_capture_t receive_ = nullptr;
	void *context_ = nullptr;
	std::atomic<bool> removed_{true}, destroyed_{false};

	static void capture(void *opaque, obs_source_t *source, const audio_data *audio, bool muted)
	{
		auto &self = *static_cast<WeakAudioTap *>(opaque);
		if (!self.removed())
			self.receive_(self.context_, source, audio, muted);
	}
	static void on_remove(void *opaque, calldata_t *)
	{
		static_cast<WeakAudioTap *>(opaque)->removed_.store(true, std::memory_order_release);
	}
	static void on_destroy(void *opaque, calldata_t *)
	{
		auto &self = *static_cast<WeakAudioTap *>(opaque);
		self.removed_.store(true, std::memory_order_release);
		// Last access to the context, after capture quiescence.
		self.destroyed_.store(true, std::memory_order_release);
	}

public:
	WeakAudioTap() = default;
	WeakAudioTap(const WeakAudioTap &) = delete;
	WeakAudioTap &operator=(const WeakAudioTap &) = delete;
	~WeakAudioTap()
	{
		if (source_)
			std::terminate();
	}
	bool attached() const noexcept { return source_ != nullptr; }
	bool removed() const noexcept { return removed_.load(std::memory_order_acquire); }
	// Owned temporary strong reference; caller releases.
	obs_source_t *lock_source() const noexcept { return source_ ? obs_weak_source_get_source(source_) : nullptr; }
	// Caller holds a strong ref throughout attachment.
	bool attach(obs_source_t *source, obs_source_audio_capture_t receive, void *context)
	{
		if (source_ || !source || !receive || obs_source_removed(source) ||
		    !(obs_source_get_output_flags(source) & OBS_SOURCE_AUDIO))
			return false;
		source_ = obs_source_get_weak_source(source);
		if (!source_)
			return false;
		receive_ = receive;
		context_ = context;
		destroyed_.store(false, std::memory_order_relaxed);
		removed_.store(false, std::memory_order_relaxed);
		auto *signals = obs_source_get_signal_handler(source);
		signal_handler_connect(signals, "destroy", on_destroy, this);
		signal_handler_connect(signals, "remove", on_remove, this);
		if (obs_source_removed(source))
			removed_.store(true, std::memory_order_release);
		obs_source_add_audio_capture_callback(source, capture, this);
		return true;
	}
	bool detach()
	{
		if (!source_)
			return true;
		removed_.store(true, std::memory_order_release);
		if (auto *ref = lock_source()) {
			obs_source_remove_audio_capture_callback(ref, capture, this);
			auto *signals = obs_source_get_signal_handler(ref);
			signal_handler_disconnect(signals, "destroy", on_destroy, this);
			signal_handler_disconnect(signals, "remove", on_remove, this);
			obs_source_release(ref);
		} else if (!destroyed_.load(std::memory_order_acquire)) {
			return false;
		}
		obs_weak_source_release(source_);
		source_ = nullptr;
		receive_ = nullptr;
		context_ = nullptr;
		return true;
	}
};
} // namespace starter::runtime
