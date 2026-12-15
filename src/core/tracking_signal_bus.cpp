#include "tracking_signal_bus.hpp"
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace sight {
namespace {
using Clock = std::chrono::steady_clock;
struct Bus {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<const TrackingSignal>> channels;
    std::atomic<uint64_t> next_publisher{1};
    uint64_t next_sequence = 1;
};
Bus& bus() {
    // Keep this per-process bus alive until the OS tears down the process.
    // OBS/Qt can begin static destruction while the MediaPipe worker is still
    // publishing (notably if X11 disconnects during shutdown). A normal
    // function-local static Bus would destruct its unordered_map first and
    // cause a real use-after-free. Tests reproduce this under AddressSanitizer.
    static Bus* const shared = new Bus;
    return *shared;
}
constexpr size_t MaxChannels = 64;
constexpr size_t MaxChannelLength = 96;
}

uint64_t TrackingSignalBus::new_publisher_id()
{
    return bus().next_publisher.fetch_add(1);
}

bool TrackingSignalBus::publish(const std::string& channel, uint64_t publisher,
                                TrackingKind kind, const TrackingData& data,
                                uint32_t width, uint32_t height, SourceIdentity source)
{
    if (channel.empty() || channel.size() > MaxChannelLength || publisher == 0 ||
        width == 0 || height == 0 ||
        data.landmarks.size() > 500 || data.blendshapes.size() > 64)
        return false;
    auto snapshot = std::make_shared<TrackingSignal>();
    snapshot->kind = kind;
    snapshot->data = data;
    snapshot->source_width = width;
    snapshot->source_height = height;
    snapshot->publisher = publisher;
    snapshot->source = source;
    std::shared_ptr<const TrackingSignal> retired;
    Bus& state = bus();
    std::lock_guard lock(state.mutex);
    auto it = state.channels.find(channel);
    if (it == state.channels.end() && state.channels.size() >= MaxChannels)
        return false;
    if (it != state.channels.end() && it->second->publisher != publisher)
        return false;
    snapshot->sequence = state.next_sequence++;
    snapshot->updated = Clock::now();
    retired = std::move(state.channels[channel]);
    state.channels[channel] = std::move(snapshot);
    return true;
}

bool TrackingSignalBus::publish_matte(const std::string& channel,uint64_t publisher,
    std::optional<FrameRect> bounds,uint32_t width,uint32_t height,
    SourceIdentity source,Clock::time_point captured){
    if(channel.empty()||channel.size()>MaxChannelLength||!publisher||!width||!height||
       source==SourceIdentity{}||captured.time_since_epoch().count()<=0||
       captured>Clock::now()||(bounds&&!valid_subject(*bounds)))return false;
    auto snapshot=std::make_shared<TrackingSignal>();
    snapshot->matte=true;snapshot->matte_bounds=bounds;snapshot->publisher=publisher;
    snapshot->source=source;snapshot->source_width=width;snapshot->source_height=height;
    snapshot->updated=captured;
    std::shared_ptr<const TrackingSignal> retired;
    auto& state=bus();std::lock_guard lock(state.mutex);
    auto it=state.channels.find(channel);
    if(it==state.channels.end()?state.channels.size()>=MaxChannels:it->second->publisher!=publisher)return false;
    snapshot->sequence=state.next_sequence++;
    retired=std::move(state.channels[channel]);
    state.channels[channel]=std::move(snapshot);
    return true;
}

bool TrackingSignalBus::publish_group(
    const std::array<std::string,3>& channels,
    uint64_t publisher, const std::array<TrackingData,3>& data,
    uint32_t width, uint32_t height, SourceIdentity source)
{
    if (publisher == 0 || width == 0 || height == 0 ||
        channels[0] == channels[1] || channels[0] == channels[2] ||
        channels[1] == channels[2])
        return false;
    for(size_t i=0;i<3;++i) {
        if (channels[i].empty() || channels[i].size() > MaxChannelLength ||
            data[i].landmarks.size() > 500 || data[i].blendshapes.size() > 64)
            return false;
    }
    constexpr std::array<TrackingKind,3> kinds{
        TrackingKind::Face, TrackingKind::Body, TrackingKind::Hand
    };
    std::array<std::shared_ptr<TrackingSignal>,3> snapshots;
    std::array<std::shared_ptr<const TrackingSignal>,3> retired;
    for(size_t i=0;i<3;++i) {
        auto snapshot=std::make_shared<TrackingSignal>();
        snapshot->kind=kinds[i];
        snapshot->data=data[i];
        snapshot->source_width=width;
        snapshot->source_height=height;
        snapshot->publisher=publisher;
        snapshot->source=source;
        snapshots[i]=std::move(snapshot);
    }
    Bus& state=bus();
    std::lock_guard lock(state.mutex);
    size_t new_channels=0;
    for(const auto& channel:channels) {
        const auto it=state.channels.find(channel);
        if(it==state.channels.end()) ++new_channels;
        else if(it->second->publisher!=publisher) return false;
    }
    if(state.channels.size()+new_channels>MaxChannels)
        return false;
    const auto now=Clock::now();
    for(size_t i=0;i<3;++i) {
        snapshots[i]->sequence=state.next_sequence++;
        snapshots[i]->updated=now;
        retired[i]=std::move(state.channels[channels[i]]);
        state.channels[channels[i]]=std::move(snapshots[i]);
    }
    return true;
}

bool TrackingSignalBus::read(const std::string& channel,
                             std::chrono::milliseconds max_age, TrackingSignal& out)
{
    return read_if_changed(channel,max_age,0,out)==TrackingRead::Changed;
}

namespace {
std::shared_ptr<const TrackingSignal> read_snapshot(
    const std::string& channel, std::chrono::milliseconds max_age, bool nonblocking)
{
    if(channel.empty() || max_age.count() <= 0) return {};
    Bus& state=bus();
    std::unique_lock lock(state.mutex,std::defer_lock);
    if(nonblocking) {
        if(!lock.try_lock()) return {};
    } else lock.lock();
    const auto it=state.channels.find(channel);
    if(it==state.channels.end() || it->second->matte || Clock::now()-it->second->updated>max_age) return {};
    return it->second;
}
}
std::shared_ptr<const TrackingSignal> TrackingSignalBus::read_shared(
    const std::string& channel, std::chrono::milliseconds max_age)
{
    return read_snapshot(channel,max_age,false);
}
std::shared_ptr<const TrackingSignal> TrackingSignalBus::try_read_shared(
    const std::string& channel, std::chrono::milliseconds max_age)
{
    return read_snapshot(channel,max_age,true);
}
TrackingRead TrackingSignalBus::read_if_changed(const std::string& channel,
                             std::chrono::milliseconds max_age,
                             uint64_t known_sequence, TrackingSignal& out)
{
    const auto snapshot=read_shared(channel,max_age);
    if(!snapshot) return TrackingRead::Unavailable;
    if(known_sequence && snapshot->sequence==known_sequence) return TrackingRead::Unchanged;
    out=*snapshot;
    return TrackingRead::Changed;
}

FramingRead TrackingSignalBus::try_read_framing(const std::string& channel,
        std::chrono::milliseconds max_age, FramingSignal& out,
        std::optional<SourceIdentity> expected) {
    out={};
    if(channel.empty()||max_age.count()<=0)return FramingRead::Missing;
    auto& state=bus();
    std::unique_lock lock(state.mutex,std::try_to_lock);
    if(!lock)return FramingRead::Busy;
    auto it=state.channels.find(channel);
    if(it==state.channels.end())return FramingRead::Missing;
    const auto snapshot=it->second;
    lock.unlock();
    const auto& s=*snapshot;
    if(expected){
        if(*expected==SourceIdentity{}||s.source==SourceIdentity{})return FramingRead::UnknownSource;
        if(s.source!=*expected)return FramingRead::WrongSource;
    }
    if(Clock::now()-s.updated>max_age)return FramingRead::Expired;
    if(s.kind==TrackingKind::Hand)return FramingRead::Unsupported;
    out={s.matte?s.matte_bounds:subject_bounds(s.data.landmarks),s.source_width,s.source_height,s.publisher};
    return FramingRead::Ready;
}

void TrackingSignalBus::withdraw(const std::string& channel, uint64_t publisher)
{
    std::shared_ptr<const TrackingSignal> retired;
    Bus& state=bus();
    std::lock_guard lock(state.mutex);
    auto it=state.channels.find(channel);
    if(it!=state.channels.end() && it->second->publisher==publisher) {
        retired=std::move(it->second);
        state.channels.erase(it);
    }
}

void TrackingSignalBus::clear_for_tests()
{
    Bus& state = bus();
    std::lock_guard lock(state.mutex);
    state.channels.clear();
    state.next_sequence = 1;
}
}
