# B2.0 engine contract probe

What each tier's exact engine image does with request ids, priorities, cancellation and
completion on every generation route the gateway exposes (`/v1/chat/completions`,
`/v1/completions`, `/v1/responses`, `/v1/messages`), text and image. The results feed the B2
contract matrix; source reading alone does not close that gate.

| file | role |
|---|---|
| `b2c.pbs` | the test job: one GPU, the arms one after another |
| `arm.sh` | one arm: production launch, `driver.py`, cleanup; leftovers checked in this job's session only |
| `arms/*.toml` | four arms: large (SGLang 0.5.18), small (qwen38), medium vLLM 0.31 as deployed (fcfs) and with `--scheduling-policy priority` |
| `driver.py` | the probe (Python 3.6, stdlib), against one engine with ONE running slot |
| `dryrun.sh` | every arm's launch argv with apptainer stubbed (no GPU, no engine) |
| `mock_engine.py`, `selftest.py` | local check: the driver, run against a model of the job 91493 results, must reproduce `docs/validation/b2-engine-contract.json` |

Every arm runs `gemma-3-4b-it` (text + image) in the tier's image, launched by worker.pbs's own
TOML reader (lines 57-343 at v0.6.3, copied as `worker_toml_env.sh`) and backend code, keyed with a
key derived from a throwaway secret. SGLang arms get the flags the gateway's enforce mode passes
(`LLMGW_PRIORITY_SCHEDULING=1`, threshold 50, default 20). Not reproduced: the production models'
EAGLE speculative decoding, HiCache, MTP and parsers (model specific); the contract under test sits
in the HTTP, tokenizer and scheduler layers.

How an ordering round reads: a long blocker holds the single slot, request A is queued, then B
0.5 s later; whichever streams first was scheduled first. Two rounds per mechanism (A=0,B=30, then
A=30,B=0) give `higher_first`, `lower_first` or `ignored_fifo`.

Safety: one job, never `worker.pbs`, never the registry, the gateway or a production worker; the
production worker secret is never read; synthetic prompts only; the job never matches processes
by user or pattern across the node (a `SCHEDULER_QUEUE` node can also run course-101's worker).

Deploy (head, then submit only with owner approval):

    D=<gateway-checkout>/logs/probes/b2-contract
    # copy this directory to $D, plus pbs/_backends -> $D/backends and
    # sed -n '57,343p' pbs/worker.pbs > $D/worker_toml_env.sh   (from the deployed tag)
    qsub $D/b2c.pbs

Local check: `python3 selftest.py` (about 4 minutes; all four profiles must print OK).
