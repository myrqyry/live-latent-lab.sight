#include "core/gguf_diffusion_wire.hpp"
#include <cassert>
#include <iostream>
using namespace sight::ggufwire;
int main(){
 Request r;
 r.width=256;r.height=256;r.steps=4;r.seed_lo=42;
 r.cfg=std::bit_cast<uint32_t>(1.2f);r.strength=std::bit_cast<uint32_t>(.65f);
 r.prompt=5;r.negative=2;r.payload=rgb_bytes(r.width,r.height);
 assert(valid(r));r.payload=0;assert(valid(r));
 r.width=257;assert(!valid(r));r.width=256;
 r.payload=4;assert(!valid(r));r.payload=0;
 r.steps=0;assert(!valid(r));r.steps=4;
 r.cfg=0x7fc00000;assert(!valid(r));r.cfg=std::bit_cast<uint32_t>(1.f);
 r.prompt=max_prompt+1;assert(!valid(r));r.prompt=5;
 r.seed_hi=0x80000000;assert(!valid(r));r.seed_hi=0;
 assert(valid(r));assert(plain_prompt("hello world")&&plain_prompt(""));
 assert(!plain_prompt("<lora:foo>")&&!plain_prompt(std::string_view("a\0b",3)));
 Reply p{magic,r.width,r.height,rgb_bytes(r.width,r.height)};
 assert(valid_reply(p,r));++p.payload;assert(!valid_reply(p,r));
 std::cout<<"GGUF_WIRE_PASS=1\n";
}
