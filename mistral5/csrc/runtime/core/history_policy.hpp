#pragma once
namespace hbm5::native {
// Zero preserves the original spec-mode paths. A history policy changes
// only which candidate IDs are staged and which verified rows can commit.
enum class HistoryPolicy : int { Off, Vote4, Switch8 };
} // namespace hbm5::native
