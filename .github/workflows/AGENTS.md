# GitHub Actions

Keep quality commands in the [pre-commit configuration](../../.pre-commit-config.yaml). CI runs both stages on the locked environment. The compatibility matrix independently resolves base dependencies at the minimum and current Python versions.

Build CPU images on native Linux x86-64 and ARM64 runners. Stage external weights before disabling networking for the inference tests. Publish the multi-platform tag only after both native jobs succeed.

Keep Pages deployment on main and the manual trigger. Audit the locked environment weekly and on demand. Scope permissions to each workflow and job.
