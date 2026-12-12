#include "common/initialization-guard.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sys/wait.h>
#include <cstdlib>

namespace fs = std::filesystem;
using sight::initialization::InitGuard;
#define CHECK(c) do { if (!(c)) { std::cerr << __LINE__ << ": " << #c << "\n"; return 1; } } while (false)

int main()
{
    char path[] = "/tmp/sight-init-guard-test-XXXXXX";
    CHECK(mkdtemp(path));
    struct Temp {
        fs::path path;
        ~Temp() { std::error_code ec; fs::remove_all(path, ec); }
    } temp{path};
    std::string error;
    const auto begin = [&](InitGuard& g, const std::string& identity = "model-a",
                           const std::string& retry = "") {
        return g.begin(temp.path, identity, error, "test-", "GPU", retry);
    };
    fs::path marker;
    {
        InitGuard active;
        CHECK(begin(active));
        for (const auto& entry : fs::directory_iterator(temp.path)) marker = entry.path();
        CHECK(!marker.empty() && fs::file_size(marker) == 1);
        InitGuard busy;
        CHECK(!begin(busy));
        CHECK(error.find("already in progress") != std::string::npos);
        // Reusing an armed object must neither switch identity nor lose its fd.
        CHECK(!begin(active, "model-b"));
        CHECK(std::distance(fs::directory_iterator(temp.path), fs::directory_iterator{}) == 1);
        CHECK(!begin(active));
        CHECK(fs::file_size(marker) == 1);
        CHECK(!begin(busy, "model-b"));
    }
    CHECK(fs::file_size(marker) == 0);
    struct stat before{};
    CHECK(stat(marker.c_str(), &before) == 0);
    // Exercise the real guard in a subprocess, deliberately skipping its destructor.
    auto child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        InitGuard interrupted;
        _exit(begin(interrupted) ? 0 : 1);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(fs::file_size(marker) == 1);
    {
        InitGuard blocked;
        CHECK(!begin(blocked));
        CHECK(blocked.interrupted_marker() == marker.string());
        CHECK(error.find("interrupted") != std::string::npos);
        InitGuard wrong;
        CHECK(!begin(wrong, "model-a", marker.string() + ".wrong"));
        CHECK(fs::file_size(marker) == 1);
        // The failed guard is still alive, but must not hold a lease.
        {
            InitGuard retry;
            CHECK(begin(retry, "model-a", blocked.interrupted_marker()));
            InitGuard competitor;
            CHECK(!begin(competitor, "model-a", marker.string()));
            CHECK(fs::file_size(marker) == 1);
        }
        CHECK(fs::file_size(marker) == 0);
    }
    struct stat after{};
    CHECK(stat(marker.c_str(), &after) == 0 && before.st_ino == after.st_ino);
    // An ordinary scoped failure/return clears pending, rather than blocking
    // a subsequent initialization as though the process had crashed.
    { InitGuard normal; CHECK(begin(normal)); }
    CHECK(fs::file_size(marker) == 0);
    // Reject non-regular marker files without modifying their contents.
    fs::remove(marker);
    CHECK(mkfifo(marker.c_str(), 0600) == 0);
    { InitGuard invalid; CHECK(!begin(invalid)); }
    CHECK(fs::is_fifo(marker));
    fs::remove(marker);
    auto model = temp.path / "model.bin";
    { std::ofstream out(model); out << "model"; }
    std::string identity;
    CHECK(sight::initialization::append_identity(identity, model.string()));
    auto old_identity = identity;
    { std::ofstream out(model, std::ios::app); out << "changed"; }
    identity.clear();
    CHECK(sight::initialization::append_identity(identity, model.string()) && identity != old_identity);
    std::cout << "INIT_GUARD_PASS process-crash exact-retry inode-preserved single-use lock-release\n";
}
