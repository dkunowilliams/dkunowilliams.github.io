# dkunowilliams.github.io

## Run locally

```bash
bundle install        # first time only
bundle exec jekyll serve --livereload
```

Then open http://localhost:4000. `jekyll serve` automatically replaces `url` from
`_config.yml` with `http://localhost:4000`, and internal links use the
`relative_url` filter, so nothing needs to be edited before pushing to GitHub.

Don't copy files out of `_site/` into the repo — that's generated output.
