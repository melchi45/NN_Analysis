window.BENCHMARK_DATA = {
  "lastUpdate": 1796868767377,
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
      }
    ]
  }
}