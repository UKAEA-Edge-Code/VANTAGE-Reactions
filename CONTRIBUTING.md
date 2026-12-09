# Contributing to VANTAGE-Reactions
Disclaimer: These instructions are work-in-progress
1. If an issue for the contribution does not exist then create one, otherwise either refer to one that has been assigned to you or assign yourself to an open one.
2. Create a fork of the repo. Do not do this for every issue addresed only the first issue you want to work on, any work on subsequent issues can be conducted on this forked repo (with a branch per issue as outlined in the next step).
3. Clone the forked repo to your local machine if you haven't already. Create a branch from `main` with the following naming scheme: `${developer_name}/${issue_number}_${short_issue_description}`. Here, `${developer_name}` can be any identifier but for consistency please choose your GitHub username, `${issue_number}` is just the issue number(without `#`). Please keep `${short_issue_description}` brief but clear to avoid excessively long branch names.
4. Develop and implement the feature on this new branch and check that it works. Write the appropriate tests for the new feature and check that the tests (both new and old) pass. This will also be done on the creation of a pull request but only for the base configuration (gcc and CPU-only), if there are any configuration specific changes that have been made, it is vital that they are tested by the developer on the relevant hardware (eg. changes that might affect builds meant for GPU).
5. Pull from original repo's `main` branch to your local forked `main` branch and merge any updates into your local feature branch before pushing your feature branch to your forked remote repo. This ensures that any merge conflicts can be handled before the pull request is created. (Remember to push the feature branch regularly to the remote forked repo to act as a backup and prevent a loss of code locally)
6. Once the issue has been addressed and the remote version of the feature branch is up-to-date with the local version, create a pull request from your branch to the original repo's main branch. Mention the issue number (**with** `#`) in the pull request description to link the pull request to the issue so that the issue can be closed when the pull request is merged.
7. NOTE: When creating a pull request to the original repo be mindful of the source-destination for the pull request (ie. double check the `base_repository`(the original repo) and the `head_repository`(forked repo) are set correctly).
8. The options on the pull request will need to be decided on a per-case basis in terms of whether to delete the source branch and/or squash the commits upon merging.
9. Assign a reviewer (someone other than yourself) to review and merge the pull request. Note that merging will be disabled by default if any tests fail.

> **Build-configuration coverage:** `VANTAGE-Reactions` is built as a compiled runtime library (it ships pre-compiled function definitions, template instantiations and SYCL device code in `libVANTAGE-Reactions.so`). For any change that touches the public headers, the public symbol surface, the explicit instantiations under `src/`, or the `extern template` declarations in the public headers, the local `unit_tests` run must pass.

## Template parameter naming

Use uppercase names ending in `_T` for type template parameters and lowercase names with underscores for non-type template parameters. When exposing a type parameter through a `using` declaration, expand `_T` to `_TYPE`. When exposing a non-type parameter as a member constant, use the uppercase form of its name. For example:

```cpp
template <typename SOMETHING_T, int some_int>
struct Foo {
  using SOMETHING_TYPE = SOMETHING_T;
  static const int SOME_INT = some_int;
};
```
