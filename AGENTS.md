# Working on Inferno

Use this file at the start of every session, including after switching tools or accounts. The project history belongs in Git. A chat transcript is not required to resume work.

## Before editing

1. Check the current branch and local changes. Fetch the latest `origin/main` and check open pull requests and issue claims. With a GitHub connector, resolve the current main SHA and read the files at that revision. If offline, say which revision you have and flag the missing refresh.
2. Read [progress](docs/PROGRESS.md), [decisions](docs/DECISIONS.md) and the relevant [plan](docs/PLAN.md) milestone. Verify claims against code and tests. Merged code establishes current behavior. Accepted decisions establish intent. Record discrepancies before relying on either.
3. Choose one unclaimed task. Publish a task ID, track, branch, base SHA and files in a linked issue or draft PR before overlapping work. Recheck for simultaneous claims. Use a separate branch per task, for example `model/m0-fixture` or `systems/m0-loader`. Coordinate shared interfaces before editing them.
4. Preserve uncommitted work and other contributors' entries. If two changes conflict, reconcile them against the latest main and rerun affected tests. Never force-push shared history.

## Before handing off

- Append one entry to [progress](docs/PROGRESS.md) for each meaningful checkpoint, blocker or handoff. Include actual commands, results, remaining risks and the next concrete action. Keep entries in the same change as the work. Reference a tested commit or PR, avoiding self-referential commit IDs.
- Append design choices to [decisions](docs/DECISIONS.md). Distinguish a proposal from an accepted change. For a reversal, add a superseding entry and link the prior ID. Update the plan if scope or dependencies changed.
- Refresh main and active PRs again before publishing. Resolve concurrent log edits by retaining both entries. A local edit is invisible to other agents until shared. Work on a branch is pending integration until merged.
- Verify the diff, tests and author/committer identity before pushing. Use a public alias and GitHub noreply email. Keep secrets, private prompts, local paths, raw chat logs, downloaded models and machine-specific logs out of Git. Stage only intended files.
- After publishing, verify the remote revision and report the task ID, branch or PR, tests and next action. If unable to publish, label the handoff local only.

For clients that do not automatically read this file, point them to `AGENTS.md` on the latest main before each session.
