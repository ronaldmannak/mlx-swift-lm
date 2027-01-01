// Copyright © 2026 PicoMLX. All rights reserved.

import MLX
import MLXLMCommon

/// Form the batched inputs for native one-query attention without joining or rotating each row.
package enum MuseExactHistory {
    private static let gather = MLXFast.metalKernel(
        name: "muse_exact_ring_rows",
        inputNames: ["historyK", "historyV", "newK", "newV", "origin", "slot", "window"],
        outputNames: ["keys", "values"],
        source: """
            const int lane = thread_index_in_simdgroup;
            const int i = thread_position_in_grid.x / 32;
            const int j = i % window;
            const int head = threadgroup_position_in_grid.y;
            const int row = threadgroup_position_in_grid.z;
            const int output = ((row * 2 + head) * window + j) * 128 + lane * 4;
            // Map the native one-token slot order into the chronological tail and proposals.
            // The logical window ends at 'last'. Source indices 0 ..< window-1
            // address the old tail, followed by the block through this row.
            int last = slot + row;
            if (last >= window) last -= window;
            int src = window - 1 + row - last + j;
            if (j > last) src -= window;
            const bool proposed = src >= window - 1;
            if (proposed) {
                src -= window - 1;
            } else {
                src += origin;
                if (src >= historyK_shape[2]) src -= historyK_shape[2];
            }
            for (int c = 0; c < 4; ++c) {
                const int d = lane * 4 + c;
                keys[output + c] = proposed
                    ? newK[head * newK_strides[1] + src * newK_strides[2] + d * newK_strides[3]]
                    : historyK[head * historyK_strides[1] + src * historyK_strides[2] + d * historyK_strides[3]];
                values[output + c] = proposed
                    ? newV[head * newV_strides[1] + src * newV_strides[2] + d * newV_strides[3]]
                    : historyV[head * historyV_strides[1] + src * historyV_strides[2] + d * historyV_strides[3]];
            }
            """, ensureRowContiguous: false)

    package static func rows(
        _ ring: RotatingKVCache, _ keys: MLXArray, _ values: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard Device.defaultDevice().deviceType == .gpu, let window = ring.maxSize,
            (8 ... 2048).contains(window), ring.offset >= window, ring.canOrderRows,
            keys.ndim == 4, keys.shape == [1, 2, keys.dim(2), 128], values.shape == keys.shape,
            keys.dtype == .float16, values.dtype == .float16,
            (2 ... min(window, 16)).contains(keys.dim(2)),
            let (k, v, start) = ring.attentionTail(window - 1),
            k.ndim == 4, k.shape == [1, 2, k.dim(2), 128], v.shape == k.shape,
            k.dtype == .float16, v.dtype == .float16,
            k.dim(2) >= window - 1, k.dim(2) <= Int(Int32.max) - window,
            (0 ..< k.dim(2)).contains(start), (0 ..< window).contains(ring.nextAttentionSlot)
        else { return nil }
        return dispatch(k, v, keys, values, start: start, slot: ring.nextAttentionSlot, window: window)
    }

    private static func dispatch(
        _ k: MLXArray, _ v: MLXArray, _ keys: MLXArray, _ values: MLXArray,
        start: Int, slot: Int, window: Int
    ) -> (MLXArray, MLXArray) {
        let width = keys.dim(2)
        let shape = [width, 2, window, 128]
        let result = gather(
            [
                k, v, keys, values, MLXArray(Int32(start)), MLXArray(Int32(slot)),
                MLXArray(Int32(window)),
            ],
            grid: (window * 32, 2, width), threadGroup: (256, 1, 1),
            outputShapes: [shape, shape], outputDTypes: [.float16, .float16])
        return (result[0], result[1])
    }

    #if canImport(Metal)
        static func verificationHint() -> MLXArray {
            let window = 2048
            let history = MLXArray.zeros([1, 2, window, 128], dtype: .float16)
            let block = MLXArray.zeros([1, 2, 4, 128], dtype: .float16)
            return dispatch(history, history, block, block, start: 0, slot: 0, window: window).0
        }
    #endif
}

#if canImport(Metal)
    extension MuseGlimmerDFlashRegistration {
        /// Lazy compiler input for the first verification with a full Glimmer 1.5 window.
        @_spi(Pico)
        public static func verificationGatherHint() -> MLXArray {
            MuseExactHistory.verificationHint()
        }
    }
#endif
