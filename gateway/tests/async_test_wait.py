"""Bounded asyncio test waits with task stacks; never use against production."""
import asyncio
import io


def task_diagnostics(phase):
    out = io.StringIO()
    out.write(f"Timed out waiting for {phase}\n")
    for task in sorted(asyncio.all_tasks(), key=lambda t: t.get_name()):
        out.write(f"\nTask {task.get_name()}: done={task.done()} cancelling={task.cancelling()}\n")
        task.print_stack(file=out)
    return out.getvalue()


async def bounded(awaitable, phase, timeout=5.0):
    """Unlike wait_for, expiration does not wait indefinitely for cancellation."""
    future = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait({future}, timeout=timeout)
        if not done:
            raise AssertionError(task_diagnostics(phase))
        return future.result()
    finally:
        if not future.done():
            future.cancel()
            await asyncio.wait({future}, timeout=0.1)
        # Retrieve errors even if cancellation finishes after the bounded grace.
        def consume(task):
            if not task.cancelled():
                task.exception()
        future.add_done_callback(consume)
