#pragma once
namespace hbm5::native::p8 {
inline constexpr bool compact(bool mx,int rank) {return mx && rank!=64;}
inline constexpr bool shared(int layer) {return layer>=1;}
inline constexpr bool split(int start) {return start<72;}
inline constexpr bool leaf() {return true;}
inline constexpr bool up() {return true;}
inline constexpr bool dsa() {return true;}
constexpr int matrix=3072*4096, plane=matrix/32*17;
}
