// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#ifndef _WIN32
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace starter::runtime {

enum class ChildState { idle, running, exited, lost };
enum class ChildTarget { process, group };

// Worker/control lane only. Adopt only a successfully spawned, unreaped
// direct child. Group mode requires a dedicated group with PGID == child PID.
// No concurrent waiter, external reaper, or SIGCHLD auto-reap configuration.
// The caller owns spawn, pipes, readiness and cancellation policy.
class PosixChild {
	pid_t pid_ = -1;
	ChildTarget target_ = ChildTarget::process;

	ChildState reap(int &status, int flags) noexcept
	{
		if (pid_ <= 0)
			return ChildState::idle;
		pid_t result;
		do {
			result = waitpid(pid_, &status, flags);
		} while (result < 0 && errno == EINTR);
		if (result == 0)
			return ChildState::running;
		const bool exited = result == pid_;
		pid_ = -1;
		return exited ? ChildState::exited : ChildState::lost;
	}

public:
	PosixChild() = default;
	PosixChild(const PosixChild &) = delete;
	PosixChild &operator=(const PosixChild &) = delete;
	~PosixChild() { stop(); }

	bool adopt(pid_t pid, ChildTarget target = ChildTarget::process) noexcept
	{
		if (pid <= 0 || pid_ > 0)
			return false;
		pid_ = pid;
		target_ = target;
		return true;
	}
	pid_t pid() const noexcept { return pid_; }
	ChildState poll(int &status) noexcept { return reap(status, WNOHANG); }

	ChildState wait_for(int &status, std::chrono::steady_clock::duration duration)
	{
		using namespace std::chrono;
		const auto deadline = steady_clock::now() + duration;
		for (;;) {
			const auto state = poll(status);
			if (state != ChildState::running)
				return state;
			const auto remaining = deadline - steady_clock::now();
			if (remaining <= steady_clock::duration::zero())
				return state;
			std::this_thread::sleep_for(
				std::min(remaining, duration_cast<steady_clock::duration>(milliseconds(10))));
		}
	}

	// Grace applies to direct children. Group cancellation deliberately
	// retains the unreaped leader until after signaling the owned group.
	// SIGKILL + waitpid is not a hard deadline for uninterruptible OS tasks.
	void stop(std::chrono::steady_clock::duration grace = {}) noexcept
	{
		if (pid_ <= 0)
			return;
		int status = 0;
		if (target_ == ChildTarget::group) {
			// WNOWAIT checks ownership without releasing the numeric PID.
			// If the leader has exited but descendants remain, the PGID is
			// still reserved until we reap the leader.
			siginfo_t info{};
			int rc;
			do {
				rc = waitid(P_PID, static_cast<id_t>(pid_), &info, WEXITED | WNOHANG | WNOWAIT);
			} while (rc < 0 && errno == EINTR);
			if (rc < 0) {
				pid_ = -1;
				return;
			}
			kill(-pid_, SIGKILL);
		} else {
			if (poll(status) != ChildState::running)
				return;
			if (grace > std::chrono::steady_clock::duration::zero()) {
				kill(pid_, SIGTERM);
				if (wait_for(status, grace) != ChildState::running)
					return;
			}
			kill(pid_, SIGKILL);
		}
		reap(status, 0);
	}
};
} // namespace starter::runtime
#endif
