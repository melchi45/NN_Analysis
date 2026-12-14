window.BENCHMARK_DATA = {
  "lastUpdate": 1797219832538,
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
      }
    ]
  }
}