"""Simulate every legal producer/epilogue interleaving using the actual CUDA carry slot addresses."""
from pathlib import Path
import subprocess


def test_compact_three_slot_ring_preserves_each_balanced_tree_node(tmp_path):
    include = Path(__file__).resolve().parents[3] / "_vendor/deep_gemm/include"
    executable = tmp_path / "leaf_lifetimes"
    program = """
#include <isoexec_reductions/leaf_tmem.cuh>
#include <array>
#include <cassert>
#include <string>
using Tile = std::array<std::string, 4>;
using isoexec_reductions::leaf_carry_slot;
int schedules = 0;
void enumerate(Tile tile, int leaf, int pair) {
  if (pair == 4) { ++schedules; return; }
  // The MMA warp waits for the old producer slots before leaves 3, 5 and 7.
  if (leaf < 8 && (leaf < 3 || leaf % 2 == 0 || pair > (leaf - 3) / 2)) {
    Tile next = tile;
    next[leaf % 3] = std::to_string(leaf);
    enumerate(next, leaf + 1, pair);
  }
  if (leaf < 2 * pair + 2) return;
  std::string node = "(" + tile[2 * pair % 3] + tile[(2 * pair + 1) % 3] + ")";
  int level = 0;
  while ((pair >> level) & 1) {
    node = "(" + tile[leaf_carry_slot<8, 3>(pair, level)] + node + ")";
    ++level;
  }
  if (pair < 3) tile[leaf_carry_slot<8, 3>(pair, level)] = node;
  else assert(node == "(((01)(23))((45)(67)))");
  enumerate(tile, leaf, pair + 1);
}
int main() { enumerate({}, 0, 0); assert(schedules > 1); }
"""
    subprocess.run(["c++", "-std=c++17", "-O2", "-I", str(include), "-x", "c++", "-", "-o", str(executable)],
                   input=program, text=True, check=True)
    subprocess.run([executable], check=True)
