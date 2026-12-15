#include "core/tracking_signal_bus.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <thread>
namespace {
// Registered BEFORE first bus use. C++ static destructors registered later
// would otherwise destroy the bus before this late exit-time consumer.
void verify_exit_time_bus() {
  sight::TrackingData points;
  points.landmarks.resize(1);
  sight::TrackingSignal sample;
  if (!sight::TrackingSignalBus::publish(
          "exit/face", 77, sight::TrackingKind::Face, points, 1, 1) ||
      !sight::TrackingSignalBus::read("exit/face",
                                      std::chrono::milliseconds(100), sample) ||
      sample.data.landmarks.size() != 1)
    std::_Exit(90);
  std::fputs("SIGHT_TRACKING_BUS_EXIT_SAFE\n", stdout);
  std::fflush(stdout);
}
} // namespace
int main() {
  if (std::atexit(verify_exit_time_bus) != 0)
    return 40;
  using namespace std::chrono_literals;
  sight::TrackingSignalBus::clear_for_tests();
  const auto a = sight::TrackingSignalBus::new_publisher_id();
  const auto b = sight::TrackingSignalBus::new_publisher_id();
  if (!a || a == b)
    return 1;
  sight::TrackingData face;
  face.landmarks.resize(478);
  face.landmarks[4].x = 0.23f;
  face.landmarks[4].y = 0.76f;
  face.blendshapes = {.12f, .43f};
  face.has_head_transform = true;
  face.head_transform[12] = .6f;
  if (!sight::TrackingSignalBus::publish(
          "camera/face", a, sight::TrackingKind::Face, face, 640, 360))
    return 2;
  sight::TrackingSignal result;
  if (!sight::TrackingSignalBus::read("camera/face", 300ms, result) ||
      result.publisher != a || result.data.landmarks.size() != 478 ||
      result.data.landmarks[4].x != .23f ||
      result.data.blendshapes[1] != .43f ||
      result.data.head_transform[12] != .6f || result.source_width != 640 ||
      result.source_height != 360)
    return 3;
  const auto held = sight::TrackingSignalBus::read_shared("camera/face", 300ms);
  const auto held_again = sight::TrackingSignalBus::try_read_shared("camera/face", 300ms);
  if (!held || held_again != held || held->data.landmarks[4].x != .23f)
    return 41;
  const auto sequence = result.sequence;
  using sight::TrackingRead;
  sight::TrackingSignal unchanged;
  unchanged.data.landmarks.resize(1);
  unchanged.data.landmarks[0].x = 7.f;
  // The unchanged path must not copy or modify any output payload.
  for (int i=0;i<120;++i)
    if (sight::TrackingSignalBus::read_if_changed("camera/face",300ms,sequence,unchanged)
        != TrackingRead::Unchanged || unchanged.data.landmarks.size()!=1 ||
        unchanged.data.landmarks[0].x!=7.f || unchanged.sequence!=0)
      return 16;
  if (sight::TrackingSignalBus::read_if_changed("camera/face",300ms,0,unchanged)
      != TrackingRead::Changed || unchanged.sequence!=sequence ||
      unchanged.data.landmarks.size()!=478)
    return 17;
  if (sight::TrackingSignalBus::read_if_changed("missing",300ms,sequence,unchanged)
      != TrackingRead::Unavailable)
    return 18;

  // Immutable copies: local consumer changes do not affect publisher.
  result.data.landmarks[4].x = 1.0f;
  if (!sight::TrackingSignalBus::read("camera/face", 300ms, result) ||
      result.data.landmarks[4].x != .23f)
    return 4;
  // Duplicate publishers cannot silently hijack existing channels.
  if (sight::TrackingSignalBus::publish(
          "camera/face", b, sight::TrackingKind::Body, {}, 640, 360))
    return 5;
  sight::TrackingSignalBus::withdraw("camera/face", b);
  if (!sight::TrackingSignalBus::read("camera/face", 300ms, result))
    return 6;
  if (sight::TrackingSignalBus::read("camera/face", 0ms, result))
    return 7;
  std::this_thread::sleep_for(4ms);
  if (sight::TrackingSignalBus::read("camera/face", 1ms, result))
    return 8;
  if (sight::TrackingSignalBus::read_if_changed("camera/face",1ms,sequence,unchanged)
      != TrackingRead::Unavailable)
    return 19;
  // A no-face result is explicitly published, not replaced with stale eyes.
  if (!sight::TrackingSignalBus::publish(
          "camera/face", a, sight::TrackingKind::Face, {}, 640, 360))
    return 9;
  if (!sight::TrackingSignalBus::read("camera/face", 300ms, result) ||
      !result.data.landmarks.empty() || result.sequence <= sequence)
    return 10;
  if (sight::TrackingSignalBus::read_if_changed("camera/face",300ms,sequence,unchanged)
      != TrackingRead::Changed || !unchanged.data.landmarks.empty())
    return 20;
  if (held->sequence != sequence || held->data.landmarks[4].x != .23f ||
      sight::TrackingSignalBus::read_shared("camera/face", 300ms) == held)
    return 42;
  sight::TrackingSignalBus::withdraw("camera/face", a);
  if (sight::TrackingSignalBus::read_shared("camera/face", 300ms) ||
      held->data.landmarks.size() != 478)
    return 43;
  if (sight::TrackingSignalBus::read_if_changed("camera/face",300ms,unchanged.sequence,unchanged)
      != TrackingRead::Unavailable)
    return 21;

  if (sight::TrackingSignalBus::read("camera/face", 300ms, result))
    return 11;
  if (!sight::TrackingSignalBus::publish(
          "camera/face", b, sight::TrackingKind::Body, {}, 640, 360))
    return 12;
  sight::TrackingSignalBus::clear_for_tests();
  if (sight::TrackingSignalBus::read("camera/face", 300ms, result))
    return 13;
  sight::TrackingData hands;
  hands.hands.resize(2);
  hands.hands[0].landmarks.resize(21);
  hands.hands[0].gesture = "Victory";
  hands.hands[0].gesture_score = .92f;
  hands.hands[0].pinch = .7f;
  hands.hands[1].landmarks.resize(21);
  hands.landmarks = hands.hands[0].landmarks;
  if (!sight::TrackingSignalBus::publish(
          "camera/hand", b, sight::TrackingKind::Hand, hands, 512, 512))
    return 14;
  if (!sight::TrackingSignalBus::read("camera/hand", 300ms, result) ||
      result.data.hands.size() != 2 ||
      result.data.hands[0].gesture != "Victory" ||
      result.data.hands[0].pinch != .7f)
    return 15;
  // Source identity belongs to the captured observation, not its channel name.
  const auto cam = sight::source_identity("12345678-1234-1234-1234-123456789abc");
  const auto other = sight::source_identity("abcdef01-1234-1234-1234-123456789abc");
  sight::FramingSignal framing;
  using sight::FramingRead;
  if(sight::TrackingSignalBus::try_read_framing("camera/hand",300ms,framing,cam)!=FramingRead::UnknownSource)
    return 44;
  if(!sight::TrackingSignalBus::publish("camera/face",a,sight::TrackingKind::Face,face,640,360,cam))
    return 45;
  if(sight::TrackingSignalBus::try_read_framing("camera/face",300ms,framing,other)!=FramingRead::WrongSource)
    return 46;
  if(sight::TrackingSignalBus::try_read_framing("camera/face",300ms,framing,cam)!=FramingRead::Ready ||
     framing.width!=640 || framing.height!=360 || framing.publisher!=a)
    return 47;
  if(!sight::TrackingSignalBus::publish("camera/hand",b,sight::TrackingKind::Hand,hands,512,512,cam) ||
     sight::TrackingSignalBus::try_read_framing("camera/hand",300ms,framing,cam)!=FramingRead::Unsupported)
    return 48;
  sight::TrackingSignalBus::withdraw("camera/face",a);
  if(sight::TrackingSignalBus::try_read_framing("camera/face",300ms,framing,cam)!=FramingRead::Missing)
    return 49;
  const auto now=std::chrono::steady_clock::now();
  std::vector<uint8_t> mask(100*100,0);
  for(unsigned y=20;y<80;++y)for(unsigned x=30;x<70;++x)mask[y*100+x]=255;
  mask[0]=255;
  auto bounds=sight::matte_subject_bounds(mask,100,100,128);
  if(!bounds||std::abs(bounds->x-.3f)>.001f||std::abs(bounds->w-.4f)>.001f)return 50;
  if(!sight::TrackingSignalBus::publish_matte("matte",a,bounds,640,360,cam,now))return 51;
  if(sight::TrackingSignalBus::read_shared("matte",300ms)||sight::TrackingSignalBus::try_read_shared("matte",300ms))return 52;
  if(sight::TrackingSignalBus::try_read_framing("matte",300ms,framing,cam)!=FramingRead::Ready||!framing.subject)return 53;
  if(sight::TrackingSignalBus::try_read_framing("matte",300ms,framing,other)!=FramingRead::WrongSource)return 54;
  if(sight::TrackingSignalBus::publish_matte("matte",b,bounds,640,360,cam,now))return 55;
  if(!sight::TrackingSignalBus::publish_matte("matte",a,{},640,360,cam,now))return 56;
  if(sight::TrackingSignalBus::try_read_framing("matte",300ms,framing,cam)!=FramingRead::Ready||framing.subject)return 57;
  if(!sight::TrackingSignalBus::publish_matte("matte",a,bounds,640,360,cam,now-1s))return 58;
  if(sight::TrackingSignalBus::try_read_framing("matte",300ms,framing,cam)!=FramingRead::Expired)return 59;
  sight::TrackingSignalBus::withdraw("matte",a);
  if(sight::TrackingSignalBus::try_read_framing("matte",300ms,framing,cam)!=FramingRead::Missing)return 60;
  std::cout << "PASS: timestamped face/body signal bus has independent copies, "
               "expiry,"
               " explicit no-subject, and single-owner channels\n";
}
