# Git Setup and Initial Commit

This document guides you through setting up the repository and making the initial commit.

---

## Step 1: Review What Will Be Committed

```bash
# See all files that will be added
git status

# Check specific files
ls -la
```

You should see:
- Documentation files (README.md, ROADMAP.md, etc.)
- Python package (neural_spectrum/)
- Examples (examples/)
- Configuration files (setup.py, pyproject.toml, etc.)
- Tests directory (empty structure)

---

## Step 2: Add All Files

```bash
# Add all project files
git add .

# Verify what's staged
git status
```

---

## Step 3: Make Initial Commit

```bash
git commit -m "Initial commit: NeuralNetSpectrum project foundation

Complete architectural scaffolding for neural network spectral analysis
library based on free probability theory.

Includes:
- Comprehensive documentation (README, ROADMAP, theory docs)
- Python package structure (neural_spectrum/)
- Core classes (SpectralAnalyzer, FreeConvolutionEngine)
- Development guidelines (CONTRIBUTING, IMPLEMENTATION_GUIDE)
- Build system (setup.py, pyproject.toml)
- Example code (examples/simple_mlp.py)
- Test directory structure

Phase 1 (MVP) implementation can now begin.
See ROADMAP.md for detailed development plan.
See PROJECT_SUMMARY.md for what's implemented vs TODO.
See QUICK_START_DEV.md to start contributing.

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

---

## Step 4: Set Up Remote Repository

### Option A: GitHub (Recommended)

1. Go to https://github.com/new
2. Create new repository named `NeuralNetSpectrum`
3. **Important**: Don't initialize with README, .gitignore, or license (we have these)
4. Copy the remote URL

Then:
```bash
# Add remote
git remote add origin https://github.com/YOUR_USERNAME/NeuralNetSpectrum.git

# Verify
git remote -v

# Push
git branch -M main
git push -u origin main
```

### Option B: GitLab

```bash
# Similar process, use GitLab URL
git remote add origin https://gitlab.com/YOUR_USERNAME/NeuralNetSpectrum.git
git push -u origin main
```

---

## Step 5: Verify Repository

After pushing, check on GitHub/GitLab:

- [ ] README.md displays correctly
- [ ] File structure is correct
- [ ] All files uploaded
- [ ] License shows correctly

---

## Step 6: Set Up Development Branch

```bash
# Create development branch for Phase 1 work
git checkout -b dev/phase-1-mvp

# Push development branch
git push -u origin dev/phase-1-mvp
```

---

## Step 7: Create Initial Issues (Optional)

On GitHub, create issues for Phase 1 tasks:

1. **Issue #1**: Implement S-transform numerical inversion
   - Label: `Phase 1`, `core`, `math`
   - Priority: Critical
   - See: `IMPLEMENTATION_GUIDE.md`

2. **Issue #2**: Implement empirical Jacobian computation
   - Label: `Phase 1`, `core`
   - Priority: High

3. **Issue #3**: Implement dynamical isometry metric
   - Label: `Phase 1`, `metrics`
   - Priority: High

4. **Issue #4**: Add basic spectral visualization
   - Label: `Phase 1`, `visualization`
   - Priority: Medium

5. **Issue #5**: Write test suite
   - Label: `Phase 1`, `testing`
   - Priority: High

---

## Step 8: Set Up Project Board (Optional)

Create GitHub Project board with columns:
- **Backlog**: All future tasks from ROADMAP.md
- **Phase 1 - To Do**: Immediate MVP tasks
- **In Progress**: Currently working on
- **Review**: Awaiting code review
- **Done**: Completed tasks

---

## Step 9: Configure Repository Settings

### On GitHub:

1. **Settings → General**
   - Description: "Spectral analysis of neural networks via free probability theory"
   - Website: (your docs site, if any)
   - Topics: `deep-learning`, `pytorch`, `spectral-analysis`, `free-probability`, `random-matrix-theory`

2. **Settings → Branches**
   - Set `main` as default branch
   - Add branch protection rules:
     - Require pull request reviews
     - Require status checks to pass
     - (Add these after setting up CI)

3. **Settings → Features**
   - ✓ Issues
   - ✓ Wiki (for additional docs)
   - ✓ Discussions (for Q&A)

---

## Step 10: Create Initial Milestones

1. **Milestone: Phase 1 - MVP**
   - Due date: 3 months from now
   - Description: Fully connected networks, basic spectral analysis
   - Link to issues #1-5

2. **Milestone: Phase 2 - Extended Architectures**
   - Due date: 6 months from now
   - Description: CNNs, RNNs, advanced metrics

---

## Workflow for Future Development

### Feature Development

```bash
# Always work on feature branches
git checkout main
git pull origin main
git checkout -b feature/implement-s-transform

# Make changes, commit often
git add neural_spectrum/free_probability/engine.py
git commit -m "Implement S-transform inversion

- Use Newton's method for numerical inversion
- Validated on Marchenko-Pastur distribution
- Added tests

Fixes #1"

# Push and create PR
git push origin feature/implement-s-transform
# Then create Pull Request on GitHub
```

### Code Review Workflow

1. Someone submits PR
2. Automated tests run (CI - to be set up)
3. Code review by maintainer
4. Revisions if needed
5. Merge to main
6. Delete feature branch

---

## Setting Up CI/CD (Future)

When ready for automated testing:

1. Create `.github/workflows/tests.yml`
2. Set up GitHub Actions to:
   - Run pytest on every PR
   - Check code style (black, isort)
   - Run type checking (mypy)
   - Generate coverage report

Example workflow file provided in CONTRIBUTING.md

---

## Tagging Releases

When Phase 1 MVP is complete:

```bash
git checkout main
git pull origin main

# Create annotated tag
git tag -a v0.1.0 -m "Release v0.1.0: Phase 1 MVP

First working release with:
- Free probability spectral analysis
- Empirical Jacobian computation
- Basic metrics (isometry, condition number)
- Support for fully connected networks
- Example notebooks and documentation

See CHANGELOG.md for details."

# Push tag
git push origin v0.1.0
```

Then create GitHub Release with:
- Release notes
- Changelog
- Installation instructions
- Breaking changes (if any)

---

## Useful Git Commands

```bash
# Check what's changed
git status
git diff

# Commit history
git log --oneline --graph

# Undo last commit (keep changes)
git reset --soft HEAD~1

# Discard local changes
git checkout -- filename

# Update from remote
git pull origin main

# List branches
git branch -a

# Delete branch (after merging)
git branch -d feature/old-branch
git push origin --delete feature/old-branch
```

---

## Repository Maintenance

### Weekly
- Review open issues
- Respond to discussions
- Merge approved PRs
- Update project board

### Monthly
- Update ROADMAP.md with progress
- Write progress blog post (optional)
- Review and close stale issues

### Per Release
- Update version in `neural_spectrum/version.py`
- Update CHANGELOG.md
- Tag release
- Create GitHub Release
- Announce on relevant forums

---

## Backup Strategy

Since this is on GitHub:
- Automatic backup via GitHub
- Consider local backups for important branches
- Export issues periodically (GitHub CLI: `gh issue list --json`)

---

## Collaboration Guidelines

### For Maintainers

- Review PRs within 1 week
- Be welcoming to new contributors
- Keep documentation updated
- Write clear commit messages
- Tag issues appropriately

### For Contributors

- Read CONTRIBUTING.md
- Follow code style
- Write tests
- Update docs
- Be patient with review process

---

## Next Steps

After completing this setup:

1. ✅ Repository is online and accessible
2. ✅ Issues are created for Phase 1 tasks
3. ✅ Development branch exists
4. ✅ Ready for first real implementation

**Now**: Start implementing! See QUICK_START_DEV.md

---

## Troubleshooting

### "Permission denied (publickey)"
Solution: Set up SSH keys or use HTTPS with credentials

### "Remote already exists"
Solution: `git remote remove origin` then add again

### "Merge conflict"
Solution: Resolve conflicts manually, test, then commit

### "Failed to push"
Solution: Pull first (`git pull origin main`), resolve conflicts, then push

---

## Resources

- [Git Documentation](https://git-scm.com/doc)
- [GitHub Guides](https://guides.github.com/)
- [Conventional Commits](https://www.conventionalcommits.org/)

---

**Ready to commit? Run the commands in Steps 2-4 above!**
