# FlatPPL Examples

Examples of FlatPPL, the Flat Portable Probabilistic Language.

- [`examples/`](examples): introductory and applied models, including
  [Monty Hall with an unreliable host](examples/monty-hall.flatppl),
  [a bakery’s stocking decision](examples/bakery.flatppl) and
  [five queries for one detector response](examples/hs3-response/response.flatppl).
- [`statistics/`](statistics): statistical case studies with data and comparisons to published results.
- [`posteriordb/`](posteriordb): posteriorDB models with separate data files
  and links to independent density checks.
- [`epinow2/`](epinow2): estimate daily infections and reproduction numbers from reported case counts.
- [`physics/`](physics): the MAGIC Crab Nebula spectrum, the LEGEND-200 double-beta decay search, the MADMAX axion search, the CRESST-III low-mass dark matter search, KamLAND geoneutrinos, the CUPID-Mo double-beta decay search, and the Belle II and NA62 rare-decay measurements.

## Puzzles and decisions

- **Selection.** How impressive is a [psychic octopus](examples/psychic-octopus.flatppl)?
  What can a [speedrun leaderboard](examples/speedrun.flatppl) tell us about unpublished attempts?
- **Dependence.** Does a washing machine lose [socks in pairs](examples/socks.flatppl)?
  Does a [cursed painting](examples/cursed-painting.flatppl) change what people report?
- **Games.** Count [riffle shuffles](examples/riffles.flatppl), compare
  [nontransitive dice](examples/nontransitive-dice.flatppl) or choose a reply in
  [Penney’s game](examples/penney.flatppl).
- **Stopping.** Solve the [secretary problem](examples/secretary.flatppl) with noisy
  interviews and imperfect memory.

## Everyday predictions

- Does [“also”](examples/also.flatppl) predict another “also”? Estimate how long the pattern lasts.
- After a [switch between projects](examples/side-quest.flatppl), how often does the next switch
  lead back? Estimate whether [one more commit](examples/last-commit.flatppl) will follow tonight.
- Identify a [season premiere](examples/premiere.flatppl) from file size and runtime alone.

## About FlatPPL

FlatPPL is a minimal, inference-agnostic stochastic language for specifying
probabilistic models.

## Writing examples

The playground publishes the directories listed in `collections.json`, in list
order. Each record has a top-level directory `path` and a display `title`.
An optional `exclude` list hides collection-relative file paths from the sidebar.
The files remain available for imports and existing links.
Keep existing paths stable because playground links use the full file path.

Add a collection by creating a peer directory and adding its record to the list:

```json
{ "path": "posteriordb", "title": "PosteriorDB" }
```

Use letters, digits, underscores, and hyphens for collection paths, starting
with a letter or digit. Paths must be unique without regard to case. Keep the
`examples` entry. The names `demo`, `test-cases`, `new`, `user`, `vendor`, and
`theme` belong to the playground and cannot name collections.

The sidebar mirrors nested folders. The build copies support files alongside
models, and lists `.flatppl`, `.md`, `.markdown`, `.hs3.json`, `.pyhf.json`,
`.json`, `.csv`, and `.wsv` files. Unlisted repository directories are not published.
New content appears after the next playground build and deployment.

### Format

Each model reads as a short document in the playground notebook and as clean source.
[`eight-schools`](examples/eight-schools.flatppl) is a short example and
[`two-nucleon`](physics/EGM/two-nucleon.flatppl) a long one.

**Header.** Open with a `%%%` block:

1. A `#` title.
2. The `**Preliminary.**` notice, if it applies. Keep it directly under the title.
3. One short paragraph with the question and the idea of the model.
4. `**Paper.**` or `**Source.**` with a linked reference.
5. A table of published values to compare with, if there are any.
6. `**Try it.**` with what to select and what to look at.

Put derivations, assumptions and data provenance in the section that uses them.

**Sections.** Start each section with a `###` block that holds a `##` heading and optional prose:

```
###
## Priors

The programmes share a population.
###

mu ~ Normal(0, 5)  % Population mean effect
```

Use Data, Priors, Model, Posterior and Derived quantities where they fit. Long models add topic
headings. Do not put a line that starts with `###` inside a block, because it closes the block.

**Comments.** The notebook shows each `#` line as its own paragraph. Use `#` for a single line and a
`###` block for anything longer. Write links as Markdown.

**Captions.** A trailing `%` is a caption shown beside its binding: sentence case, no trailing
period, about 40 characters, with units (`% Integrated luminosity in pb⁻¹`). Caption data,
parameters and results. Skip the caption where the equation is already clear.

**Layout.** Indent by 4 spaces and keep lines within 100 characters. Long links and data rows are
exempt. Do not align columns. When a call wraps, put its arguments on their own lines and end with a
trailing comma. Write records as `record(a = a)`, not `(a = a)`.

`flatppl fmt` deletes `#` comments, so format by hand.

## Funding

This work was supported by Germany's Federal Ministry of Research, Technology
and Space (BMFTR) within the ErUM-Data programme under grant FKZ 05D25PC1
(DEMOS consortium).

## License

[MIT](LICENSE)
