# Website

The LLM Evaluation Guide website is built using [Docusaurus](https://docusaurus.io/), a modern static website generator.

### Installation

```
$ npm install
```

### Local Development

```
$ npm run start
```

This command starts a local development server and opens up a browser window. Most changes are reflected live without having to restart the server.

### Build

```
$ npm run build
```

This command generates static content into the `build` directory and can be served using any static contents hosting service.

## Changing a plan

Use **Back** to change the task or the availability of reference outputs.
The guide keeps methods that still fit both answers and removes the others.
If you reverse a change, select any removed methods again in **Suggestions**.

For example, start with the **Reference-Based Summarisation** preset and
change the reference answer to **No**. The guide keeps G-Eval and removes
BERTScore and ROUGE-L because they require reference outputs. Review the
coverage in **Summary** to see which qualities and risks still need attention.

The guide also checks saved selections and presets against the current
catalogue when you open them. Only eligible methods contribute to coverage.

## Testing the guide

From the `guide` directory, use Node.js 24 to match CI. Install the locked
dependencies and the Chromium headless shell once.

```sh
npm ci
npx playwright install --only-shell chromium
```

The browser tests start a local server for the production build. Rebuild
after changing the guide so the tests run against your latest changes.

```sh
npm run build
npm test
```
