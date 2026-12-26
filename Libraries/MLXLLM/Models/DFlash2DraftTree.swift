// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXLMCommon

/// A tree of drafted tokens. Row 0 is the anchor, and parents precede their children.
///
/// The selector scores 16 candidates at each block position. One chain spends every row on
/// a single guess. A tree spends the same rows on the likeliest paths together, so a wrong
/// guess near the start can still have its alternative checked in the same pass.
struct DFlash2DraftTree {
    /// `[L]` int32 token ids.
    let tokens: MLXArray
    /// `[L]` int32 parent rows, -1 for the anchor.
    let parents: MLXArray
    /// Where each row sits, for a target with convolution windows of `K` inputs.
    let layout: LFM3TreeLayout

    /// What the target made of a tree.
    struct Outcome {
        let path: LFM3TreePath
        /// `[1]` int32: the target's token after the accepted rows, the next anchor.
        let next: MLXArray
        /// `[L + 1]` int32: how many tokens follow, then the accepted drafts and `next`.
        let packed: MLXArray
    }

    /// Grow the tree best first: each step adds the unused child with the likeliest path.
    ///
    /// - Parameters:
    ///   - logProbabilities: `[D, K, K]` log probability of candidate `c` at depth `d`
    ///     after candidate `p` one level up. Depth 0 follows the anchor and reads `p = 0`.
    ///   - candidates: `[D, K]` token ids.
    ///   - anchor: `[1]` token id.
    ///   - nodes: drafted rows, fewer than `K`.
    ///   - window: the target's convolution width.
    ///   - chain: extend only the newest row, which gives the selector's greedy path.
    init(
        logProbabilities: MLXArray, candidates: MLXArray, anchor: MLXArray, nodes: Int,
        window: Int, chain: Bool = false
    ) {
        let (depth, width) = (candidates.dim(0), candidates.dim(1))
        precondition(logProbabilities.shape == [depth, width, width])
        precondition(nodes > 0 && nodes < width && width <= 32, "the root needs a spare child")
        precondition(!chain || nodes <= depth, "a chain is at most as long as the block")
        let rows = nodes + 1
        let outputs = Self.growKernel(
            [
                logProbabilities.asType(.float32), candidates.asType(.int32),
                anchor.asType(.int32),
            ],
            template: [
                ("ROWS", rows), ("DEPTH", depth), ("WIDTH", width), ("WINDOW", window),
                ("CHAIN", chain),
            ],
            grid: (1, 1, 1), threadGroup: (1, 1, 1),
            outputShapes: [[rows], [rows], [rows], [rows, rows], [rows, window]],
            outputDTypes: [.int32, .int32, .int32, .bool, .int32])
        tokens = outputs[0]
        parents = outputs[1]
        layout = LFM3TreeLayout(depths: outputs[2], ancestors: outputs[3], windows: outputs[4])
    }

    /// Follow the target from the anchor for as long as its own choice was drafted.
    ///
    /// `choices` holds the target's `[L]` int32 token after each row.
    func accept(_ choices: MLXArray) -> Outcome {
        let rows = tokens.dim(0)
        let outputs = Self.acceptKernel(
            [choices.asType(.int32), tokens, parents], template: [("ROWS", rows)],
            grid: (1, 1, 1), threadGroup: (1, 1, 1),
            outputShapes: [[rows], [1], [1], [rows + 1]],
            outputDTypes: [.int32, .int32, .int32, .int32])
        return Outcome(
            path: LFM3TreePath(rows: outputs[0], kept: outputs[1]), next: outputs[2],
            packed: outputs[3])
    }

    // One GPU thread runs each kernel. The work is a few hundred steps, and staying on the
    // GPU lets the next round start before the CPU has seen this one.

    /// `best[r]` is the score of row `r`'s likeliest unused child, and `pick[r]` that child.
    private static let growKernel = MLXFast.metalKernel(
        name: "dflash2_grow_tree", inputNames: ["scores", "candidates", "anchor"],
        outputNames: ["tokens", "parents", "depths", "ancestors", "windows"],
        source: """
            float total[ROWS];
            float best[ROWS];
            int level[ROWS];
            int slot[ROWS];
            int pick[ROWS];
            uint used[ROWS];

            tokens[0] = anchor[0];
            parents[0] = -1;
            depths[0] = 0;
            for (int j = 0; j < ROWS; ++j) ancestors[j] = j == 0;
            for (int j = 0; j < WINDOW; ++j) windows[j] = j;
            total[0] = 0;
            level[0] = 0;
            slot[0] = 0;
            used[0] = 0;

            for (int row = 0; row < ROWS; ++row) {
                int parent = -1;
                if (row > 0) {
                    parent = CHAIN ? row - 1 : 0;
                    for (int r = 1; !CHAIN && r < row; ++r) {
                        if (best[r] > best[parent]) parent = r;
                    }
                    int c = pick[parent];
                    used[parent] |= 1u << c;
                    total[row] = best[parent];
                    level[row] = level[parent] + 1;
                    slot[row] = c;
                    used[row] = 0;
                    tokens[row] = candidates[level[parent] * WIDTH + c];
                    parents[row] = parent;
                    depths[row] = level[row];
                    for (int j = 0; j < ROWS; ++j) {
                        ancestors[row * ROWS + j] = j == row || ancestors[parent * ROWS + j];
                    }
                    for (int j = 1; j < WINDOW; ++j) {
                        windows[row * WINDOW + j - 1] = windows[parent * WINDOW + j];
                    }
                    windows[row * WINDOW + WINDOW - 1] = WINDOW - 1 + row;
                }
                // Refresh the two rows whose children changed: the parent and the new row.
                for (int k = row > 0 ? 0 : 1; k < 2; ++k) {
                    int r = k == 0 ? parent : row;
                    best[r] = -INFINITY;
                    pick[r] = 0;
                    if (level[r] == DEPTH) continue;
                    int at = (level[r] * WIDTH + slot[r]) * WIDTH;
                    for (int c = 0; c < WIDTH; ++c) {
                        float score = total[r] + scores[at + c];
                        if (!(used[r] >> c & 1) && score > best[r]) {
                            best[r] = score;
                            pick[r] = c;
                        }
                    }
                }
            }
            """)

    private static let acceptKernel = MLXFast.metalKernel(
        name: "dflash2_accept_tree", inputNames: ["choices", "tokens", "parents"],
        outputNames: ["rows", "kept", "next", "packed"],
        source: """
            int row = 0;
            int count = 1;
            for (int r = 0; r < ROWS; ++r) rows[r] = 0;
            for (int r = 0; r <= ROWS; ++r) packed[r] = 0;
            // Children come after their parent, so one scan finds the whole path.
            for (int r = 1; r < ROWS; ++r) {
                if (parents[r] == row && tokens[r] == choices[row]) {
                    packed[count] = tokens[r];
                    rows[count] = r;
                    ++count;
                    row = r;
                }
            }
            packed[count] = choices[row];
            packed[0] = count;
            kept[0] = count;
            next[0] = choices[row];
            """)
}
