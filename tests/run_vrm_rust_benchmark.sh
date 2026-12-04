#!/usr/bin/env bash
# Compare the proposed Rust surface kernel with the current C++ workspace.
set -euo pipefail
if [[ $# == 0 ]]; then echo "Usage: $0 model.vrm [model.vrm ...]" >&2; exit 2; fi
repo="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d /tmp/sight-vrm-rust-XXXXXX)"
trap 'rm -rf -- "$work"' EXIT
CARGO_TARGET_DIR="$work/cargo" cargo build --offline --release --manifest-path "$repo/rust/sight-frame-core/Cargo.toml"
python3 - "$repo" "$work" <<'PY'
from pathlib import Path
import sys
repo,work=map(Path,sys.argv[1:])
src=(repo/'src/vrm/vrm_asset.cpp').read_text()
marker='void deform_into(const Asset &asset, const Pose &pose,'
assert src.count(marker)==1
# Keep the existing hierarchy/weight setup and substitute the surface loop.
body=src[src.index(marker):].rsplit('} // namespace sight::vrm',1)[0]
body=body.replace(marker,'void deform_into_rust(const Asset &asset, const Pose &pose,',1)
body=body.replace('  auto &out = workspace.frame;', '''  std::vector<Mat4> matrices;
  std::array<RawMorph,128> morphs{};
  auto &out = workspace.frame;''',1)
i=body.index('    for (size_t i = 0; i < dst.size(); ++i) {')
body=body[:i]+'''    if (skin) {
      matrices.resize(skin->joints.size());
      for (size_t j=0;j<matrices.size();++j) {
        auto &m=(*palette)[j];
        if(!m)m.emplace(multiply(global[skin->joints[j]],skin->inverse_bind[j]));
        matrices[j]=*m;
      }
    } else matrices.clear();
    if(active.size()>morphs.size())throw std::runtime_error("too many morphs");
    for(size_t j=0;j<active.size();++j){
      const auto m=active[j];
      morphs[j]={surface.morph_positions[m].data(),weights[m]};
    }
    if(!dst.empty()&&!sight_vrm_deform_surface_v1(surface.vertices.data(),dst.size(),
        morphs.data(),active.size(),matrices.data(),matrices.size(),
        &global[surface.node],dst.data(),dst.size()))
      throw std::runtime_error("Rust rejected surface");
  }
}
'''
declarations='''
#include <cstddef>
#include <type_traits>
namespace sight::vrm {
struct RawMorph { const Vec3 *deltas; float weight; };
static_assert(std::is_standard_layout_v<Vertex> && sizeof(Vertex)==64 &&
              alignof(Vertex)==4 && offsetof(Vertex,position)==0 &&
              offsetof(Vertex,normal)==12 && offsetof(Vertex,u)==24 &&
              offsetof(Vertex,v)==28 && offsetof(Vertex,joints)==32 &&
              offsetof(Vertex,weights)==48 && sizeof(int)==4);
static_assert(sizeof(Vec3)==12 && alignof(Vec3)==4 && sizeof(Mat4)==64);
extern "C" int sight_vrm_deform_surface_v1(const Vertex*,size_t,
    const RawMorph*,size_t,const Mat4*,size_t,const Mat4*,Vec3*,size_t);
'''
(work/'combined.cpp').write_text(src+declarations+body+'}\n')
bench=(repo/'tests/benchmark_vrm_deform.cpp').read_text()
bench=bench.replace('std::vector<FrameSurface> baseline_deform(const Asset&,const Pose&);',
    'void deform_into_rust(const Asset&,const Pose&,DeformWorkspace&,DeformStats*);')
bench=bench.replace('DeformWorkspace ws;','DeformWorkspace ws,cpp;')
bench=bench.replace('    std::vector<FrameSurface> old;','    const auto &old=cpp.frame;')
bench=bench.replace('old=baseline_deform(a,pose);','deform_into(a,pose,cpp);')
bench=bench.replace('deform_into(a,pose,ws);','deform_into_rust(a,pose,ws,nullptr);')
bench=bench.replace('  uint64_t growths=0,products=0,influences=0;','')
bench=bench.replace('    DeformStats stats;','')
begin=bench.index('      // Counters collected outside the timed region.')
end=bench.index('    }',begin)
bench=bench[:begin]+bench[end:]
bench=bench.replace('<<" joint_products="<<products','').replace('<<" influences="<<influences<<" steady_growths="<<growths','')
bench=bench.replace('baseline_median_ms','cpp_median_ms').replace('optimized_median_ms','rust_median_ms').replace('baseline_p95_ms','cpp_p95_ms').replace('optimized_p95_ms','rust_p95_ms')
(work/'bench.cpp').write_text(bench)
PY
"${CXX:-c++}" -std=gnu++20 -O3 -DNDEBUG -I"$repo/src" -I"$repo/src/vrm" \
 "$work/combined.cpp" "$work/bench.cpp" "$work/cargo/release/libsight_frame_core.a" \
 -ldl -lpthread -lm -o "$work/probe"
for model in "$@"; do
    printf 'Model: %s\n' "$(basename "$model")"
    "$work/probe" "$model"
done
