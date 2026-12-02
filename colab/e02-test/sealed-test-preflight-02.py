# Wait for TEST_RUN_SETUP_DONE and all three LOCAL_RUN DEMO_DONE lines.
# This cell reads only completed validation reports and prints a draft for approval.
# The test set stays closed until the draft is approved in a separate step.
if TEST_RUN is None:
    raise RuntimeError("Run the TEST_RUN setup cell successfully first")

test_run_work, _, _, _ = TEST_RUN
try:
    test_run_draft_result = test_run_call(
        "draft",
        "--work",
        test_run_work,
        "--commit",
        TEST_RUN_COMMIT,
        timeout=180,
        capture_output=True,
    )
except subprocess.CalledProcessError as exc:
    print("TEST_RUN_DRAFT_ERR " + (exc.stderr or "")[-500:], flush=True)
    raise
print("TEST_RUN_DRAFT_BEGIN", flush=True)
print(test_run_draft_result.stdout, end="", flush=True)
print("TEST_RUN_DRAFT_END", flush=True)
