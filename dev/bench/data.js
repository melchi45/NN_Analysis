window.BENCHMARK_DATA = {
  "lastUpdate": 1798874315303,
  "repoUrl": "https://github.com/melchi45/NN_Analysis",
  "entries": {
    "nn_bench throughput": [
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "f316fb5bffafbefeb76273c051091f822a932099",
          "message": "Merge pull request #5 from melchi45/feature/tooling-quality\n\nTooling and quality: steepness port, attention maps, sanitizers, benchmark history",
          "timestamp": "2026-12-10T11:12:03+09:00",
          "tree_id": "4f071189d14d4cef5a6fd38dd130653f8a72b39b",
          "url": "https://github.com/melchi45/NN_Analysis/commit/f316fb5bffafbefeb76273c051091f822a932099"
        },
        "date": 1796868767011,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 4.52979,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 52.6036,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 5.34552,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 53.3087,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 5.35254,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 54.8442,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 2442.06,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 87.5878,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1128.99,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1134.98,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 2687.25,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "847d2aad52faf353dad408d745c2d05a5a58297a",
          "message": "Merge pull request #6 from melchi45/docs/readme-layout\n\ndocs: complete the README layout section",
          "timestamp": "2026-12-14T12:43:18+09:00",
          "tree_id": "24a413fa569697356662902acb316a604b369113",
          "url": "https://github.com/melchi45/NN_Analysis/commit/847d2aad52faf353dad408d745c2d05a5a58297a"
        },
        "date": 1797219832272,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 5.34998,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 63.3881,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 8.94033,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 66.453,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 9.10233,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 70.8473,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 3887.74,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 150.046,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1812.54,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1876.23,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 4496.81,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "558e864381cecdb41274688d1029882c282033d4",
          "message": "Merge pull request #7 from melchi45/feature/cuda-linear\n\nops: optional cuBLAS backend for the linear-layer products (CUDA step 1)",
          "timestamp": "2026-12-14T13:35:57+09:00",
          "tree_id": "28e0049cdef060498efe70aae3392eadfdadc31c",
          "url": "https://github.com/melchi45/NN_Analysis/commit/558e864381cecdb41274688d1029882c282033d4"
        },
        "date": 1797223014184,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 6.84249,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 55.935,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 7.13589,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 52.2711,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 7.25432,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 57.5109,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 3221.15,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 124.59,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1925.97,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1941.68,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 3815.93,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "159873f3e588de2c765733f10799ee2d357a1f1b",
          "message": "Merge pull request #8 from melchi45/feature/cuda-linear\n\ndocs: CPU vs. CUDA learning curves for chapters 6.1, 6.3, 6.4 and 6.9",
          "timestamp": "2026-12-14T14:19:14+09:00",
          "tree_id": "e7de4682c2c9675f125b687bc41710b1520ebc80",
          "url": "https://github.com/melchi45/NN_Analysis/commit/159873f3e588de2c765733f10799ee2d357a1f1b"
        },
        "date": 1797225597949,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 7.19058,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 55.9235,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 7.26589,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 46.9523,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 7.76924,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 57.6956,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 2946.39,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 134.347,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 2051.95,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 2093.42,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 3974.68,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "7f7a7c0c2eb35f6fd34d8756c92b6fb8c9b416c9",
          "message": "Merge pull request #9 from melchi45/docs/theory-guide-link\n\ndocs: link the theory guide from the README",
          "timestamp": "2026-12-14T14:37:14+09:00",
          "tree_id": "af907a2cf017a04e2d5a6e2ac646e140213cb092",
          "url": "https://github.com/melchi45/NN_Analysis/commit/7f7a7c0c2eb35f6fd34d8756c92b6fb8c9b416c9"
        },
        "date": 1797226673643,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 4.75421,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 56.8541,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 5.36706,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 51.7346,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 5.42059,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 56.0695,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 2426.42,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 92.8171,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1152.81,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1143.78,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 2797.17,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "young.ho.kim@hanwha.com",
            "name": "김영호 (Youngho Kim)",
            "username": "yhkim-77"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "57a205862d6b9d29083b09700f9710d841445c3f",
          "message": "Merge pull request #10 from melchi45/feature/cuda-device-resident\n\nCUDA step 2: tensors with a GPU copy, and why one matrix product equals the neurons",
          "timestamp": "2026-12-14T18:53:33+09:00",
          "tree_id": "37e961c681587b8bff9bf8f14cb15ad5a6badeb9",
          "url": "https://github.com/melchi45/NN_Analysis/commit/57a205862d6b9d29083b09700f9710d841445c3f"
        },
        "date": 1797242044907,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 12.2115,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 97.0299,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 13.1568,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 87.3571,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 13.2697,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 97.9542,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 5358.6,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 213.047,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 3066.29,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 3056.09,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 6692.93,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "24bf39580121f504ad00cab18a44692340ba924f",
          "message": "Merge pull request #11 from melchi45/docs/roadmap-plan\n\ndocs: add ROADMAP.md and project skills for builds and docs",
          "timestamp": "2026-12-15T11:17:35+09:00",
          "tree_id": "bc8317b62ae011ce3083d9d2b8d6bbba8a53dd36",
          "url": "https://github.com/melchi45/NN_Analysis/commit/24bf39580121f504ad00cab18a44692340ba924f"
        },
        "date": 1797301106612,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 6.73985,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 56.1169,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 7.07543,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 51.8606,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 7.16816,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 57.8451,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 3104.41,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 124.514,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1905.81,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1897.91,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 3723.41,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "365591fcd4bc0ad4781511e7cb4f2434e3fd1f8f",
          "message": "Merge pull request #12 from melchi45/feature/chat-sft\n\nM6 step 1: chat fine-tuning (SFT) with a loss mask, stop tokens and lm_chat",
          "timestamp": "2026-12-15T14:36:24+09:00",
          "tree_id": "a5df352bad78210f3681ed5045d27d6395e107c4",
          "url": "https://github.com/melchi45/NN_Analysis/commit/365591fcd4bc0ad4781511e7cb4f2434e3fd1f8f"
        },
        "date": 1797313026153,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 6.11959,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 39.8751,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 6.69392,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 38.9731,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 6.77178,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 43.911,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 2660.54,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 110.731,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1478.12,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1500.68,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 3314.78,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "74dd67f1dba29caa21abe8afda54d1075457ca86",
          "message": "Merge pull request #13 from melchi45/docs/chat-loss-mask-comparison\n\ndocs: loss mask vs. training on every token (chapter 6.15)",
          "timestamp": "2026-12-15T15:55:20+09:00",
          "tree_id": "9501b1ba79ee5a5468f8eb39a3c2f5bc4aa6eeb1",
          "url": "https://github.com/melchi45/NN_Analysis/commit/74dd67f1dba29caa21abe8afda54d1075457ca86"
        },
        "date": 1797317767430,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 6.81445,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 57.7019,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 7.21606,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 52.3923,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 7.23271,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 58.9198,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 3091.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 124.902,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1911.21,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1927.24,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 3720.97,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "c96ebb0ca45ca259cc3625ca96630f95426c0743",
          "message": "Merge pull request #14 from melchi45/ci/cuda-compile\n\nci: build and test the CUDA configuration without a GPU",
          "timestamp": "2026-12-15T20:55:15+09:00",
          "tree_id": "7187686c047615df42b246d7dd7c7c3cd7938b85",
          "url": "https://github.com/melchi45/NN_Analysis/commit/c96ebb0ca45ca259cc3625ca96630f95426c0743"
        },
        "date": 1797335761526,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 7.97473,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 68.8593,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 8.74738,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 61.4663,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 9.07401,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 71.9742,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 3685.08,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 148.34,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1845.34,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1844.26,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 4321.48,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "2356e7f0fa1ea8b0426272ce5d1baff9d2ca5e58",
          "message": "Merge pull request #15 from melchi45/feature/lm-eval\n\nlm_eval: exact held-out loss, perplexity and bits per character",
          "timestamp": "2026-12-15T21:55:59+09:00",
          "tree_id": "bafa21a5cba53524e5b57014e867f59dafeb0b31",
          "url": "https://github.com/melchi45/NN_Analysis/commit/2356e7f0fa1ea8b0426272ce5d1baff9d2ca5e58"
        },
        "date": 1797339417327,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 6.79423,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 54.7252,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 7.25292,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 52.415,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 7.28772,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 58.8656,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 3168.06,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 124.51,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1933.78,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1934.42,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 3784.38,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "08a1ddc7e48c6f17cd48374758f7cd76e9c44af2",
          "message": "Merge pull request #16 from melchi45/feature/byte-bpe\n\nByte-level BPE with GPT-2 pre-splitting (--tokenizer bytebpe)",
          "timestamp": "2026-12-16T12:40:27+09:00",
          "tree_id": "30e4cc4c327e0307647cb4cf2b2b3e9eb0bdc7b9",
          "url": "https://github.com/melchi45/NN_Analysis/commit/08a1ddc7e48c6f17cd48374758f7cd76e9c44af2"
        },
        "date": 1797392462361,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 11.1926,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 89.8084,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 12.3774,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 82.0192,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 12.4036,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 95.8807,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 5090.58,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 209.025,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 2880.52,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 2904.58,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 5874.57,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "fb8e8b029a494b07b9ec40f1ebcfb77ad7201bd1",
          "message": "Merge pull request #17 from melchi45/feature/gpt2-import\n\nImport GPT-2 small into MiniGPT (gpt2_import)",
          "timestamp": "2026-12-16T14:44:14+09:00",
          "tree_id": "9fe54070b7fc17415a0974fcc64a40560e44bc9f",
          "url": "https://github.com/melchi45/NN_Analysis/commit/fb8e8b029a494b07b9ec40f1ebcfb77ad7201bd1"
        },
        "date": 1797399897099,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 4.96034,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 47.5629,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 5.51434,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 41.8458,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 5.52668,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 49.2898,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 2412.52,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 95.2966,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1476.97,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1487.91,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 2902.95,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "7ce0181e285d7686b7714333f447b18749a50ca3",
          "message": "Merge pull request #18 from melchi45/feature/top-p\n\nTop-p (nucleus) sampling (--top-p)",
          "timestamp": "2026-12-16T16:51:33+09:00",
          "tree_id": "c9a2fad3e740bb0106eeb6ebf75b99ee096afd4e",
          "url": "https://github.com/melchi45/NN_Analysis/commit/7ce0181e285d7686b7714333f447b18749a50ca3"
        },
        "date": 1797407538495,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 6.72424,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 57.1678,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 7.20521,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 52.6999,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 7.21394,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 58.9887,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 3113.37,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 124.896,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1926.22,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1916.2,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 3752.63,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "56f0146a1c986f3debe9bb8c3ae36e834ba9b582",
          "message": "Merge pull request #19 from melchi45/feature/batched-prefill\n\nBatched prefill: all prompts of a batch in one packed pass",
          "timestamp": "2026-12-16T19:03:15+09:00",
          "tree_id": "4c2e6318cca0ab971f9c40db54a0a8279178780b",
          "url": "https://github.com/melchi45/NN_Analysis/commit/56f0146a1c986f3debe9bb8c3ae36e834ba9b582"
        },
        "date": 1797415450913,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 4.91834,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 48.0338,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 5.45207,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 41.888,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 5.56337,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 50.2609,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 2419.54,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 95.5068,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1468.6,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1481.63,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 3009.36,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 3112.22,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 3278.21,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "74976670dfcfec782478e441dcb1808541afbf97",
          "message": "Merge pull request #21 from melchi45/fix/lm-eval-memory\n\nlm_eval: lower the batch to fit a memory budget (--max-memory)",
          "timestamp": "2026-12-16T22:18:22+09:00",
          "tree_id": "12e6795b1968bc55e901eac7b8cebafc3dc88080",
          "url": "https://github.com/melchi45/NN_Analysis/commit/74976670dfcfec782478e441dcb1808541afbf97"
        },
        "date": 1797427158139,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 6.52854,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 52.3107,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 7.17995,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 46.7589,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 7.24581,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 55.1071,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 2918.67,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 118.612,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1491.62,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1478.5,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 3682.15,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 3803.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 4144.15,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "ed5b29f218989646044f1620fc28ba3efc9540d1",
          "message": "Merge pull request #22 from melchi45/feature/gpt2-sft\n\ndocs: chat fine-tuning (SFT) of GPT-2 small on the synthetic tasks (6.22)",
          "timestamp": "2026-12-17T10:57:24+09:00",
          "tree_id": "1d9607736883ea18b1c26f368f37580abec09238",
          "url": "https://github.com/melchi45/NN_Analysis/commit/ed5b29f218989646044f1620fc28ba3efc9540d1"
        },
        "date": 1797472698594,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 4.51641,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 56.8107,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 5.30982,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 51.0121,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 5.41302,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 55.5956,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 2333.37,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 91.9079,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1138.39,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1130.55,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 2886.91,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 2960.52,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 3200.52,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "3afb3a9f8db02d3a07e57a51b70295be5bca6ba2",
          "message": "Merge pull request #23 from melchi45/feature/gpt2-dolly-sft\n\nSFT of GPT-2 small on human-written instructions (Dolly 15k, 6.23)",
          "timestamp": "2026-12-17T15:35:41+09:00",
          "tree_id": "50be6a4a35c0ac710fdb55852f6e1061c8fce1b4",
          "url": "https://github.com/melchi45/NN_Analysis/commit/3afb3a9f8db02d3a07e57a51b70295be5bca6ba2"
        },
        "date": 1797489389225,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 4.7281,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 54.4421,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 5.37726,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 51.4375,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 5.42517,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 55.8641,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 2399.89,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 92.0145,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1134.77,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 389.641,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 2918.66,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 2928.14,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 3211.18,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "74474c6034315674c18ae7f249e331ffc291d185",
          "message": "Merge pull request #24 from melchi45/feature/gpt2-korean-sft\n\ndocs: the same GPT-2 SFT in Korean (6.24)",
          "timestamp": "2026-12-22T11:18:45+09:00",
          "tree_id": "1f08951975bd70cc2d4ac29a822369e84e31a2f9",
          "url": "https://github.com/melchi45/NN_Analysis/commit/74474c6034315674c18ae7f249e331ffc291d185"
        },
        "date": 1797905983096,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 6.53357,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 55.305,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 7.0999,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 51.9703,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 7.13493,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 54.418,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 3070.76,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 124.213,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1894.58,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1891.94,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 3827.38,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 4012.73,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 4230.9,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "731a63b40e3bc60dacf0644e4e784fbdb1d2ade2",
          "message": "Merge pull request #25 from melchi45/feature/kogpt2-import\n\nKoGPT2 import and the Korean SFT on it (6.25)",
          "timestamp": "2026-12-22T17:48:45+09:00",
          "tree_id": "76a2f2839a77dff2746765cbb39efb1c35ea2b0e",
          "url": "https://github.com/melchi45/NN_Analysis/commit/731a63b40e3bc60dacf0644e4e784fbdb1d2ade2"
        },
        "date": 1797929373254,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 11.9264,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 93.7398,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 12.3545,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 83.2001,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 12.9217,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 97.7292,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 5177.88,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 213.923,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 3024.36,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 3018.25,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 6635.12,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 7061.87,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 7579.47,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "7a1b6a14c911db85b853b87a0a901122ffa1c30c",
          "message": "Merge pull request #26 from melchi45/feature/repetition-controls\n\nRepetition controls in decoding, measured on the Korean assistant (6.26)",
          "timestamp": "2026-12-22T19:19:19+09:00",
          "tree_id": "73308d5542f2dddb68618d8b2d6d6c9f837af11d",
          "url": "https://github.com/melchi45/NN_Analysis/commit/7a1b6a14c911db85b853b87a0a901122ffa1c30c"
        },
        "date": 1797934806715,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 9.19992,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 80.028,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 10.7632,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 72.0922,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 10.9988,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 84.6606,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 4486.01,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 175.156,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 2505.45,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 2474.75,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 5727.82,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 5787.91,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 6415.85,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "c9665fc18b8d365131f529784278d4e9dcc307cc",
          "message": "Merge pull request #27 from melchi45/feature/dpo\n\nDPO preference tuning, measured on two kinds of pairs (6.27)",
          "timestamp": "2026-12-22T22:39:34+09:00",
          "tree_id": "aab1f7752a621076e75150ef3de454eefa863813",
          "url": "https://github.com/melchi45/NN_Analysis/commit/c9665fc18b8d365131f529784278d4e9dcc307cc"
        },
        "date": 1797946826012,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 8.00617,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 68.8853,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 8.90123,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 59.5771,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 9.09727,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 70.7603,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 3702.92,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 147.82,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 1831.92,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 1805.14,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 4607.63,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 4755.51,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 5194.1,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "26e60a23e1851b562cd8ef1fa4514880f8ecc2ea",
          "message": "Merge pull request #28 from melchi45/feature/cuda-step3\n\nCUDA step 3 and the measurements of steps 2 and 3 (M1, M2; 6.13, 6.14)",
          "timestamp": "2026-12-23T15:13:17+09:00",
          "tree_id": "4daae027326d3e818702f9ade4cd7fa5e5adf940",
          "url": "https://github.com/melchi45/NN_Analysis/commit/26e60a23e1851b562cd8ef1fa4514880f8ecc2ea"
        },
        "date": 1798006446488,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 11.153,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 84.9385,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 12.2533,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 79.5165,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 12.1334,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 94.7309,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 5107.46,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 199.234,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 2729.4,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 2707.83,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 6406.23,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 6619.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 7012.43,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "507b02c8f9e5b1993a355ad5f06112b1c08e6986",
          "message": "Merge pull request #29 from melchi45/feature/cpu-perf\n\nM3: cache-blocked CPU matrix multiplication (AVX2), parallel optimizer loops",
          "timestamp": "2026-12-23T15:13:34+09:00",
          "tree_id": "f601cc8d31fd11308585c8b7e8a0e8a0301deaa2",
          "url": "https://github.com/melchi45/NN_Analysis/commit/507b02c8f9e5b1993a355ad5f06112b1c08e6986"
        },
        "date": 1798006495671,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 176.746,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 224.118,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 253.265,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 240.985,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 247.327,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 246.762,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 22736.2,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 1078.47,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 9767.45,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 9765.86,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 18757.3,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 34029.4,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 64668.1,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "65e95128c05fdcda0ac962d905b571afe1ce6990",
          "message": "Merge pull request #30 from melchi45/fix/m3-ci\n\nFix the CI after M3: chat SFT test robust to rounding; no contraction in gemm.cpp",
          "timestamp": "2026-12-23T15:56:07+09:00",
          "tree_id": "0ec5ce49850fa5090dd9bd4dd3ca1740d069681d",
          "url": "https://github.com/melchi45/NN_Analysis/commit/65e95128c05fdcda0ac962d905b571afe1ce6990"
        },
        "date": 1798009031056,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 139.71,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 153.378,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 184.89,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 173.628,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 182.157,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 189.943,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 16162.2,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 723.512,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 5952.36,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 5926.17,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 12945.5,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 21448,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 42179.9,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "762eed23c98267985e72693ce5700d948c346b0b",
          "message": "Merge pull request #31 from melchi45/feature/cpu-loops\n\nM3 second part: attention as matrix products, reused tensor buffers, AVX2 GELU",
          "timestamp": "2026-12-23T22:53:25+09:00",
          "tree_id": "fd92815e3e3d3f2fcf55993e8717b0410b7e8b21",
          "url": "https://github.com/melchi45/NN_Analysis/commit/762eed23c98267985e72693ce5700d948c346b0b"
        },
        "date": 1798034081201,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 136.566,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 171.365,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 186.99,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 188.012,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 179.501,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 193.307,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 20258,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 927.857,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 5323.3,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 5315.01,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 12381.8,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 21860.4,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 42267.4,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "dca234a5e838ce4547557496ffce027f60b0eb9d",
          "message": "Merge pull request #32 from melchi45/feature/mixed-precision\n\nM3 third part: mixed precision (bf16 / fp16 products)",
          "timestamp": "2026-12-24T16:11:50+09:00",
          "tree_id": "c3348b17bf89765451318038ea1ced390d1a75e9",
          "url": "https://github.com/melchi45/NN_Analysis/commit/dca234a5e838ce4547557496ffce027f60b0eb9d"
        },
        "date": 1798096369121,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 108.302,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 142.119,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 168.073,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 154.798,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 162.95,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 152.973,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 17867.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 297.965,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4107.1,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4182.02,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 9472.97,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16279.1,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 31512.2,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "9f3c218cf5940aeb5de2a98fb912bf2f55138de2",
          "message": "Merge pull request #33 from melchi45/feature/tinystories-base\n\nM6 step 4: 29 M base model from scratch on TinyStories",
          "timestamp": "2026-12-24T21:54:12+09:00",
          "tree_id": "5a0e7ca2b1c83b3d843d03177060e1f195f121f2",
          "url": "https://github.com/melchi45/NN_Analysis/commit/9f3c218cf5940aeb5de2a98fb912bf2f55138de2"
        },
        "date": 1798116927866,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 147.087,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 163.554,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 190.841,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 187.712,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 188.302,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 194.26,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 20156.6,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 938.611,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 5489.68,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 5500.79,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 12454.6,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 21578,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 42106.2,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "c9bfab3ed4c9189a64b4e557a97328026fd4df6c",
          "message": "Merge pull request #34 from melchi45/feature/gpu-kv-cache\n\nKV cache on the GPU (--kv-device auto|cpu|gpu, 6.32)",
          "timestamp": "2026-12-28T19:33:10+09:00",
          "tree_id": "886e34a18e527cd84366cb4d90b3c6ac960c4d5a",
          "url": "https://github.com/melchi45/NN_Analysis/commit/c9bfab3ed4c9189a64b4e557a97328026fd4df6c"
        },
        "date": 1798454054630,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 135.436,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 155.941,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 181.424,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 185.615,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 183.876,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 191.942,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 20379.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 910.421,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4791.51,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4810.14,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 12068.6,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 21112.6,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 41041.2,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "25038ce595eab95c780b4e0892cdfa9487b48e11",
          "message": "Merge pull request #35 from melchi45/feature/gen-launches\n\nGeneration steps in fewer launches: fused kernels, a CUDA graph per step (6.33)",
          "timestamp": "2026-12-28T21:44:29+09:00",
          "tree_id": "cc0e2b98288e0b6fea420f12b1a953e316cea005",
          "url": "https://github.com/melchi45/NN_Analysis/commit/25038ce595eab95c780b4e0892cdfa9487b48e11"
        },
        "date": 1798461919865,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 134.796,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 148.52,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 183.538,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 186.225,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 188.529,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 187.887,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 20097,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 835.544,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4507.59,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4505.6,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 10315.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 17245.6,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 34880.2,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "48e96758fb2fe54b80c90c9896956fb3e5220bb2",
          "message": "Merge pull request #36 from melchi45/feature/gen-bf16\n\nGeneration with 16-bit weights (--gen-precision bf16|fp16)",
          "timestamp": "2026-12-29T12:17:33+09:00",
          "tree_id": "3d6f6f64af8dce0445f553aeb29061e715ea3355",
          "url": "https://github.com/melchi45/NN_Analysis/commit/48e96758fb2fe54b80c90c9896956fb3e5220bb2"
        },
        "date": 1798514304727,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 137.644,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 147.405,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 199.79,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 184.52,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 190.477,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 190.254,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 20177.1,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 830.212,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4525.73,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4520.63,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 10494,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16887.1,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 34804,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "d2459fc4e3eb3d6a8770e61b8d997983d4f3a893",
          "message": "Merge pull request #37 from melchi45/feature/batch-decode\n\nBatch sampling in parallel, greedy decoding in one pass (6.35)",
          "timestamp": "2026-12-29T16:25:44+09:00",
          "tree_id": "d9d2f335771b05a6ac135818d2f374947f44b249",
          "url": "https://github.com/melchi45/NN_Analysis/commit/d2459fc4e3eb3d6a8770e61b8d997983d4f3a893"
        },
        "date": 1798529215855,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 136.352,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 157.754,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 184.8,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 187.512,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 187.306,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 192.485,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 20230.4,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 923.111,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 5433.03,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 5450.59,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 12468,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 21450.5,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 41461.1,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "young.ho.kim@hanwha.com",
            "name": "김영호 (Youngho Kim)",
            "username": "yhkim-77"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "6695b90597b3cf9dbd5b3aec35556197875a0faf",
          "message": "Merge pull request #38 from melchi45/feature/logits-copy\n\nGreedy token picked on the GPU, logits through pinned memory",
          "timestamp": "2026-12-29T19:40:24+09:00",
          "tree_id": "dc8d8971fb07ef84ae47a800eb124febad0dff99",
          "url": "https://github.com/melchi45/NN_Analysis/commit/6695b90597b3cf9dbd5b3aec35556197875a0faf"
        },
        "date": 1798540897813,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 131.817,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 173.317,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 173.282,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 177.916,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 187.096,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 194.239,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 20006.1,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 919.112,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 5314.55,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 5320.72,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 12410,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 21468.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 41522.1,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "8cb52b89178da62bce20dc9cb796f55d5444798d",
          "message": "Merge pull request #39 from melchi45/feature/topk-gpu\n\nTop-k candidates selected on the GPU",
          "timestamp": "2026-12-30T03:14:12+09:00",
          "tree_id": "526ba15a2df378d523122cccf8621b15922efe9a",
          "url": "https://github.com/melchi45/NN_Analysis/commit/8cb52b89178da62bce20dc9cb796f55d5444798d"
        },
        "date": 1798568113319,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 105.447,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 136.404,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 155.33,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 155.005,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 155.031,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 161.87,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 17079,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 795.572,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4743.88,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4777.76,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 10897.1,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 18677.3,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 35518.1,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "d9398f0419a748568b6c9a13d33dfda49cb5669c",
          "message": "Merge pull request #40 from melchi45/feature/eval-set\n\nFixed request set for the chat models (M6 step 5)",
          "timestamp": "2026-12-30T14:08:14+09:00",
          "tree_id": "e329eed75049fac6b0f4377d2a564b11d3fc88d7",
          "url": "https://github.com/melchi45/NN_Analysis/commit/d9398f0419a748568b6c9a13d33dfda49cb5669c"
        },
        "date": 1798607355339,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 97.201,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 84.8155,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 157.03,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 147.362,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 149.982,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 140.093,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 16059.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 699.263,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 3490.35,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 3480.53,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 8295.35,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 13533.8,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 27379.7,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "bb9a20a056967f8a2fb619514ec4561f7fdb3e34",
          "message": "Merge pull request #41 from melchi45/feature/skill-sft\n\nSFT on synthetic skill instructions, measured on the request set (6.39)",
          "timestamp": "2026-12-30T17:04:37+09:00",
          "tree_id": "973cfe46d9faa42b615085238faea18b6db196e9",
          "url": "https://github.com/melchi45/NN_Analysis/commit/bb9a20a056967f8a2fb619514ec4561f7fdb3e34"
        },
        "date": 1798617926634,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 173.092,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 205.42,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 239.264,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 225.246,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 233.365,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 229.167,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 26553.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 1341.93,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 7019.57,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 7192.03,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 15185.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 26593.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 50943.4,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "50aa3e009f4c999889909eb70abf180f0768aa7d",
          "message": "Merge pull request #42 from melchi45/docs/readme-refresh\n\nRefresh the README: theory guide, patents, layout",
          "timestamp": "2026-12-30T17:04:54+09:00",
          "tree_id": "4154e51072ddae0e4e867e99afa76c91d8656b78",
          "url": "https://github.com/melchi45/NN_Analysis/commit/50aa3e009f4c999889909eb70abf180f0768aa7d"
        },
        "date": 1798617988809,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 100.472,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 142.009,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 157.483,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 160.693,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 160.4,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 164.229,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 17787.1,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 818.893,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4180.23,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4189.48,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 9429.66,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16701.4,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 33413.9,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "a41ffa0dd0568a5bcbab0a104bf9c853e7830feb",
          "message": "Merge pull request #43 from melchi45/docs/roadmap-pr41\n\nROADMAP: the skill-instruction SFT is merged (PR #41)",
          "timestamp": "2026-12-30T17:12:22+09:00",
          "tree_id": "a628911a38a4df43312b015f94da954368d4affd",
          "url": "https://github.com/melchi45/NN_Analysis/commit/a41ffa0dd0568a5bcbab0a104bf9c853e7830feb"
        },
        "date": 1798618407492,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 91.4543,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 126.59,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 138.714,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 140.744,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 133.411,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 144.455,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 15409.1,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 716.824,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4535.78,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4545.65,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 10165.3,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16533.5,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 31034.8,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "603ccdb773ff318793b0530f05c2b94e43e9b141",
          "message": "Merge pull request #44 from melchi45/feature/calculator\n\nCalculator calls during generation (lm_chat --calculator, 6.40)",
          "timestamp": "2026-12-30T18:10:45+09:00",
          "tree_id": "2618d0d70ed09c6ecfee7c1abda6da5fe5ba7a33",
          "url": "https://github.com/melchi45/NN_Analysis/commit/603ccdb773ff318793b0530f05c2b94e43e9b141"
        },
        "date": 1798621920763,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 118.294,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 157.832,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 178.442,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 185.785,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 182.371,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 189.188,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 18530.2,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 916.557,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 5454.32,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 5466.03,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 12674.8,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 21521.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 40983.1,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "604c53f232a9ccfeb7ff8429e4e4e853377b3557",
          "message": "Merge pull request #45 from melchi45/docs/roadmap-pr44\n\nROADMAP: the calculator calls are merged (PR #44)",
          "timestamp": "2026-12-30T19:26:58+09:00",
          "tree_id": "446e4fdec512846858b6ebf99873dfb6372e6cb0",
          "url": "https://github.com/melchi45/NN_Analysis/commit/604c53f232a9ccfeb7ff8429e4e4e853377b3557"
        },
        "date": 1798626486643,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 97.0419,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 122.61,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 154.571,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 146.432,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 148.874,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 149.969,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 15980.6,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 697.88,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 3508.67,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 3511.81,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 8185.07,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 13426.8,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 26818.8,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "4c5c9964b4d3e240c5b6e60edcbb1b293d1536b2",
          "message": "Merge pull request #46 from melchi45/feature/skills-ko\n\nKorean skills and calculator on KoGPT2; calculator fix for Metaspace tokenizers",
          "timestamp": "2026-12-30T20:40:13+09:00",
          "tree_id": "53d9de8e0d28561250a878801b08b53d4e1eece0",
          "url": "https://github.com/melchi45/NN_Analysis/commit/4c5c9964b4d3e240c5b6e60edcbb1b293d1536b2"
        },
        "date": 1798630872323,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 123.962,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 151.744,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 198.908,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 187.239,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 189.341,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 185.082,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 19851.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 891.18,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4492.77,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4489.78,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 10491.2,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 17589.4,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 34618.2,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "8f361f083b89ced897ea5b8d2c2b27f7dc8a25f6",
          "message": "Merge pull request #47 from melchi45/docs/roadmap-pr46\n\nROADMAP: the Korean skills and calculator are merged (PR #46)",
          "timestamp": "2026-12-31T00:43:35+09:00",
          "tree_id": "cf5d1dce05981daf558f44ddce70f7d6d41ae0b4",
          "url": "https://github.com/melchi45/NN_Analysis/commit/8f361f083b89ced897ea5b8d2c2b27f7dc8a25f6"
        },
        "date": 1798645473919,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 98.664,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 108.836,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 135.848,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 137.346,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 138.977,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 142.911,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 15154.2,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 718.106,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4329.56,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4333,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 9899.62,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16131.8,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 30464.6,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "2bd3aa80e99bdea3631963078dfca2caf42539d5",
          "message": "Merge pull request #48 from melchi45/docs/readme-calculator\n\ndocs: README follows the theory guide to the Korean calculator calls (6.41)",
          "timestamp": "2026-12-31T13:11:43+09:00",
          "tree_id": "a47d82761846a2c388d076fa87a303ffe74b502a",
          "url": "https://github.com/melchi45/NN_Analysis/commit/2bd3aa80e99bdea3631963078dfca2caf42539d5"
        },
        "date": 1798690350522,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 178.117,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 200.648,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 242.394,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 225.849,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 232.081,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 230.85,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 27943.5,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 1361.26,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 6875.24,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 6934.2,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 15158.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 26981.4,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 53808.8,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "052bfceefeec9c570cdbfe980b08826388069baa",
          "message": "Merge pull request #49 from melchi45/feature/calc-data\n\nWider calculator data: square roots and wording learned, copying not (skill_tasks --arith wide, 6.42)",
          "timestamp": "2026-12-31T19:45:46+09:00",
          "tree_id": "56964a1d676cc98063ff5e546928b40e7a7fa702",
          "url": "https://github.com/melchi45/NN_Analysis/commit/052bfceefeec9c570cdbfe980b08826388069baa"
        },
        "date": 1798714009377,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 122.931,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 159.265,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 199.221,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 187.861,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 181.685,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 188.813,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 20417.5,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 887.43,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4533.61,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4527.82,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 10534.5,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 17038,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 33981.3,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "469c536f33b1377639cd48f7126ba502aacebcf7",
          "message": "Merge pull request #50 from melchi45/docs/readme-key-features\n\nREADME: key features at a glance",
          "timestamp": "2027-01-01T16:32:15+09:00",
          "tree_id": "372fb5bfc0f60a33ff7525e1872b2ab44ea9cad2",
          "url": "https://github.com/melchi45/NN_Analysis/commit/469c536f33b1377639cd48f7126ba502aacebcf7"
        },
        "date": 1798788798653,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 94.3361,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 126.831,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 156.438,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 141.59,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 147.129,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 150.384,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 15948,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 681.13,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 3507.57,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 3499.09,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 8161.67,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 13185,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 26748.3,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "ebd272e705abbc7c7cabb636b3fa9c01581e7978",
          "message": "Merge pull request #51 from melchi45/docs/roadmap-onnx-tools\n\nRoadmap: ONNX models as tools of the language model (M7)",
          "timestamp": "2027-01-01T16:32:22+09:00",
          "tree_id": "67005064a427f64d303f4afc96db594d32e01d56",
          "url": "https://github.com/melchi45/NN_Analysis/commit/ebd272e705abbc7c7cabb636b3fa9c01581e7978"
        },
        "date": 1798788865057,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 115.157,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 132.098,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 168.298,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 160.966,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 162.013,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 164.747,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 16511.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 824.078,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4242.17,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4243.41,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 9689.65,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16808.8,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 33714.2,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "fcd95a04bb6d8a99fb3f7385f02e60796b277c73",
          "message": "Merge pull request #52 from melchi45/docs/m8-video-analyst\n\nPlan: video analysis on request over MCP (M8)",
          "timestamp": "2027-01-01T16:42:14+09:00",
          "tree_id": "503a4776b6933d2ab8494b269e587877534f125e",
          "url": "https://github.com/melchi45/NN_Analysis/commit/fcd95a04bb6d8a99fb3f7385f02e60796b277c73"
        },
        "date": 1798789377130,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 180.018,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 202.797,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 244.102,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 229.22,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 235.68,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 233.677,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 25949.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 1321.68,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 7065.89,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 7070.77,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 15455.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 27782.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 55239.3,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "3362967353a50b41a06242691a9c9e957bbd82e8",
          "message": "Merge pull request #53 from melchi45/feature/nn-mcp\n\nnn_mcp: video analysis on request over MCP (M8 step 1)",
          "timestamp": "2027-01-01T16:46:13+09:00",
          "tree_id": "47ee51c04e9fd8ac8a107043df981d114d7b3e35",
          "url": "https://github.com/melchi45/NN_Analysis/commit/3362967353a50b41a06242691a9c9e957bbd82e8"
        },
        "date": 1798789648606,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 112.37,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 135.985,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 167.785,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 160.451,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 162.937,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 164.369,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 16889,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 817.637,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4284.62,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4276.03,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 9586.42,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16852.4,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 33835,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "ef9ef852b67917e52c84f2330e9002ae6fdd06ef",
          "message": "Merge pull request #54 from melchi45/docs/readme-diagrams\n\nREADME: remove history, explain the program in five beginner-friendly diagram views",
          "timestamp": "2027-01-01T17:02:42+09:00",
          "tree_id": "96e0e2f0c07c99e9e58c2585f49299d078c2ffb4",
          "url": "https://github.com/melchi45/NN_Analysis/commit/ef9ef852b67917e52c84f2330e9002ae6fdd06ef"
        },
        "date": 1798790616363,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 134.447,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 161.747,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 198.115,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 187.51,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 190.268,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 188.433,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 19358.8,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 829.715,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4497.64,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4501.37,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 10465.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 17000.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 34355,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "66b7c370069da6cfc85a61f1259b475442cfaeaa",
          "message": "Merge pull request #55 from melchi45/feature/request-model\n\nnn_mcp: a language model reads requests, ONNX Runtime looks at pictures (M8 steps 2 and 3)",
          "timestamp": "2027-01-01T17:21:59+09:00",
          "tree_id": "2473df386c82bba441855536acf6532c41411382",
          "url": "https://github.com/melchi45/NN_Analysis/commit/66b7c370069da6cfc85a61f1259b475442cfaeaa"
        },
        "date": 1798791794498,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 106.232,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 130.44,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 165.792,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 155.777,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 152.358,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 104.413,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 5548.99,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 821.034,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4226.5,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4236.29,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 9551.85,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16719.1,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 33465.1,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "ef50ada2421dd6db15424e723c95e289756526f2",
          "message": "Merge pull request #56 from melchi45/feature/calc-check\n\nlm_chat --check-calls: check calculator calls against the request (6.43)",
          "timestamp": "2027-01-01T18:17:47+09:00",
          "tree_id": "208b9cf2e6976382414d10f1d842d9b44188b99b",
          "url": "https://github.com/melchi45/NN_Analysis/commit/ef50ada2421dd6db15424e723c95e289756526f2"
        },
        "date": 1798795129401,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 117.036,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 133.899,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 168.844,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 161.658,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 163.516,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 165.07,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 18208.6,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 823.224,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4226.91,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4231.32,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 9351.17,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16557.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 33666.8,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "89996efa6ff1f1623fed7baf7f27998ab80a62c7",
          "message": "Merge pull request #57 from melchi45/feature/tool-registry\n\nTool registry and tool_run: calc and detect without a language model (M7 step 2)",
          "timestamp": "2027-01-01T18:24:51+09:00",
          "tree_id": "81aecedb497eda1c4f9534db6d6e40a925d1fe6a",
          "url": "https://github.com/melchi45/NN_Analysis/commit/89996efa6ff1f1623fed7baf7f27998ab80a62c7"
        },
        "date": 1798795545364,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 118.564,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 162.122,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 200.518,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 188.157,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 190.171,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 190.428,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 20222.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 885.564,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4507.64,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4490.35,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 10659.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16797.4,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 32425.3,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "6d8275c97b1c3301f582e174fd3f22df534b0bc7",
          "message": "Merge pull request #58 from melchi45/feature/tool-calls\n\nlm_chat: the model calls ONNX models as tools while it writes (M7 step 3)",
          "timestamp": "2027-01-01T18:54:25+09:00",
          "tree_id": "220a3bc4c2eb7f1b25d5578bc789bdaae9a78fb2",
          "url": "https://github.com/melchi45/NN_Analysis/commit/6d8275c97b1c3301f582e174fd3f22df534b0bc7"
        },
        "date": 1798797324075,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 104.302,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 138.539,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 153.781,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 146.147,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 154.466,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 159.856,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 17040.5,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 768.154,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4482.01,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4484.74,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 10340.2,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 17700.3,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 34354.7,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "327c4c893824cb71f11b8333acadfef0f2a721d8",
          "message": "Merge pull request #59 from melchi45/feature/mcp-look-late\n\nnn_mcp: read the request first, look only at the pictures it needs",
          "timestamp": "2027-01-01T19:07:27+09:00",
          "tree_id": "d6fc611b86b20b576d6fa69d62f5bb656dde21b9",
          "url": "https://github.com/melchi45/NN_Analysis/commit/327c4c893824cb71f11b8333acadfef0f2a721d8"
        },
        "date": 1798798095188,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 156.29,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 210.817,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 245.486,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 230.369,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 236.181,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 232.757,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 26696.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 1365.04,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 6872.33,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 6880.46,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 15333.3,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 27381,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 54246.3,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "4bc2cf5d090e0ce83ea2c88cbc013d8b64958fee",
          "message": "Merge pull request #60 from melchi45/feature/tool-data\n\nWho chooses the tool: training data and measurement (M7 step 4)",
          "timestamp": "2027-01-01T21:10:49+09:00",
          "tree_id": "37235c04026ee9324ec176f94edafb3f383aaa3a",
          "url": "https://github.com/melchi45/NN_Analysis/commit/4bc2cf5d090e0ce83ea2c88cbc013d8b64958fee"
        },
        "date": 1798805524586,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 134.679,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 163,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 187.617,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 187.41,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 179.24,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 194.977,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 20728,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 918.165,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 5125.68,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 5115.28,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 12475.6,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 21375.4,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 41509.7,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "bb108a164f82b9a6b89ba38179c85c3fc6881ad6",
          "message": "Merge pull request #61 from melchi45/feature/mcp-ask\n\nnn_mcp --chat: the tool ask answers one question in a sentence (M7 step 5)",
          "timestamp": "2027-01-01T21:51:32+09:00",
          "tree_id": "5f3c773b41595187ec590c7fe7ee8120db8fcfc5",
          "url": "https://github.com/melchi45/NN_Analysis/commit/bb108a164f82b9a6b89ba38179c85c3fc6881ad6"
        },
        "date": 1798807966753,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 94.471,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 131.251,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 141.794,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 144.47,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 144.089,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 148.128,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 15439.8,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 740.783,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4541.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4551.51,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 10176.5,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16821.1,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 31232.7,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "1863a2c96529d59bfe9894054dc2b9fbc781415d",
          "message": "Merge pull request #62 from melchi45/fix/ask-wrong-number\n\nnn_mcp: check the model's numbers against the calculator, and keep sums out of analyze",
          "timestamp": "2027-01-01T22:50:19+09:00",
          "tree_id": "c5af5ce93e60d5b90aa08182e4b76f27a86bd382",
          "url": "https://github.com/melchi45/NN_Analysis/commit/1863a2c96529d59bfe9894054dc2b9fbc781415d"
        },
        "date": 1798811485162,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 108.507,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 138.105,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 168.656,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 159.581,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 162.534,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 163.774,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 16221.3,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 813.664,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4218.58,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4222.82,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 9479.25,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16515.1,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 32433.8,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "7a860f6a0aade7562063848c26bd3ef332d2d571",
          "message": "Merge pull request #63 from melchi45/docs/m8-done\n\nROADMAP: M8 done, the extension's CI runs the published nn_mcp",
          "timestamp": "2027-01-02T00:22:41+09:00",
          "tree_id": "ac9b0a3fbbbb77c0024a66303a6b223347e5a54e",
          "url": "https://github.com/melchi45/NN_Analysis/commit/7a860f6a0aade7562063848c26bd3ef332d2d571"
        },
        "date": 1798817037008,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 106.344,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 140.806,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 157.527,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 159.777,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 162.842,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 163.206,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 16944.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 809.035,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4175.97,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4171.18,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 9498.76,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16570.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 33242,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "ba8cc79721022bc9578560720205f2ca9428e68c",
          "message": "Merge pull request #64 from melchi45/feature/onnx-export\n\nmlp_train --onnx: a trained MLP as an ONNX file",
          "timestamp": "2027-01-02T00:51:54+09:00",
          "tree_id": "281fbcefaaabd6f7ebc33e6a8eb98f2293738d7f",
          "url": "https://github.com/melchi45/NN_Analysis/commit/ba8cc79721022bc9578560720205f2ca9428e68c"
        },
        "date": 1798818772715,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 125.409,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 163.339,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 199.661,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 186.436,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 190.676,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 189.805,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 19965.3,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 878.941,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4501.26,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4524.45,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 9186.35,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 17035,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 34882.2,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "37d99181b4209b75cc549a421d9840751cb5889f",
          "message": "Merge pull request #65 from melchi45/ci/thread-sanitizer\n\nCI: search for data races between the OpenMP threads (ThreadSanitizer)",
          "timestamp": "2027-01-02T01:54:27+09:00",
          "tree_id": "9dcfb8e549466dcd4d7da6eae458d5d94d16cf9c",
          "url": "https://github.com/melchi45/NN_Analysis/commit/37d99181b4209b75cc549a421d9840751cb5889f"
        },
        "date": 1798822533754,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 110.162,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 130.28,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 168.86,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 161.066,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 161.669,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 165.919,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 17977.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 821.583,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4187.37,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4180.56,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 9255.88,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16440.8,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 33626.7,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "b1a37d7fe068c091df389d010534994e8addf9bd",
          "message": "Merge pull request #66 from melchi45/feature/train-tools\n\ntools/train_tools.py: GPT-2 and KoGPT2 against the rules with one command",
          "timestamp": "2027-01-02T12:32:19+09:00",
          "tree_id": "956f1be52fe1616f605a9900c83b3cb7a4b96cd3",
          "url": "https://github.com/melchi45/NN_Analysis/commit/b1a37d7fe068c091df389d010534994e8addf9bd"
        },
        "date": 1798860821672,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 133.395,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 157.485,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 187.867,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 185.469,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 183.43,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 188.845,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 20611.8,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 913.021,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 5335.76,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 5342.25,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 12563.7,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 21319.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 40865,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "956da6debfb5146f3f240d949c9cc7faa5cbbd66",
          "message": "Merge pull request #67 from melchi45/docs/test-list\n\nTEST.md: what still has to be tried by hand",
          "timestamp": "2027-01-02T15:49:04+09:00",
          "tree_id": "c0a4888358f629b089ae6ce4987d060b3959b04a",
          "url": "https://github.com/melchi45/NN_Analysis/commit/956da6debfb5146f3f240d949c9cc7faa5cbbd66"
        },
        "date": 1798872617937,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 142.545,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 158.796,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 186.711,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 186.854,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 181.237,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 193.091,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 20340.9,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 923.446,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 5067.04,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 5074.83,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 12308.3,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 21420.4,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 41028.5,
            "unit": "tokens/s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "melchi45@gmail.com",
            "name": "Youngho Kim",
            "username": "melchi45"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "80008d7780300fa697696cc7d53c3df97ab627d8",
          "message": "Merge pull request #68 from melchi45/docs/test-usual-times\n\nTEST.md: usual times with real cameras (F63)",
          "timestamp": "2027-01-02T16:17:22+09:00",
          "tree_id": "7fd6048e29f485f5bef385784ac8a5779d88bc6c",
          "url": "https://github.com/melchi45/NN_Analysis/commit/80008d7780300fa697696cc7d53c3df97ab627d8"
        },
        "date": 1798874314941,
        "tool": "customBiggerIsBetter",
        "benches": [
          {
            "name": "linear 256x256x256 forward",
            "value": 107.954,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 256x256x256 backward",
            "value": 139.196,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 forward",
            "value": 168.813,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x256x1024 backward",
            "value": 147.59,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 forward",
            "value": 163.023,
            "unit": "GFLOP/s"
          },
          {
            "name": "linear 1024x512x512 backward",
            "value": 165.93,
            "unit": "GFLOP/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 train throughput",
            "value": 17748.1,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (recompute)",
            "value": 787.232,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate (KV cache)",
            "value": 4125.31,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (one by one)",
            "value": 4223.87,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 generate 8 prompts (batched)",
            "value": 9550.47,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (one by one)",
            "value": 16444.6,
            "unit": "tokens/s"
          },
          {
            "name": "gpt L4 C128 T64 B8 prefill 8 prompts (batched)",
            "value": 33573.2,
            "unit": "tokens/s"
          }
        ]
      }
    ]
  }
}