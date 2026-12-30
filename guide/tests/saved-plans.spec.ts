import { expect, test, type Page } from "@playwright/test";

const classification = {
  q_task_type: "text-classification",
  q_qualities: [{ id: "correctness", importance: 5 }],
  q_references: "no",
};

async function restore(page: Page, state: object) {
  await page.goto("/evalsense/");
  await page.evaluate((plan) => {
    localStorage.setItem("llmEvalGuideState", JSON.stringify(plan));
  }, state);
  await page.goto("/evalsense/guide");
}

function savedSelections(page: Page) {
  return page.evaluate(
    () =>
      JSON.parse(localStorage.getItem("llmEvalGuideState")).selectedMethodIds,
  );
}

test("a stale summary cannot count an unsupported method's risk coverage", async ({
  page,
}) => {
  await restore(page, {
    activeStepId: "summary",
    answers: {
      ...classification,
      q_references: "yes",
      q_risks: [{ id: "hallucination", importance: 5 }],
    },
    // QAGS would cover hallucinations, but does not support classification.
    selectedMethodIds: ["qags", "accuracy", "unknown-method"],
  });
  await expect(page.getByText("• Accuracy", { exact: true })).toBeVisible();
  await expect(page.getByText("• QAGS", { exact: true })).toHaveCount(0);
  await expect(
    page.getByText("• Risk: Hallucinations", { exact: true }),
  ).toBeVisible();
  await expect(page.getByText(/All specified qualities and risks/)).toHaveCount(
    0,
  );
  await expect.poll(() => savedSelections(page)).toEqual(["accuracy"]);
});

test("old suggestions are rebuilt and compatible methods still count", async ({
  page,
}) => {
  await restore(page, {
    activeStepId: "suggestions",
    answers: classification,
    selectedMethodIds: ["accuracy", "g-eval"],
    suggestionsData: {
      filteredMethods: [],
      desiredRisks: [],
      desiredQualities: [],
    },
  });
  await expect(
    page.getByRole("heading", { name: "G-Eval", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Accuracy", exact: true }),
  ).toHaveCount(0);
  await page.getByRole("button", { name: "Next" }).click();
  await expect(page.getByText("• G-Eval", { exact: true })).toBeVisible();
  await expect(
    page.getByText(/All specified qualities and risks/),
  ).toBeVisible();
  await expect.poll(() => savedSelections(page)).toEqual(["g-eval"]);
});

test("a preset takes precedence over a saved plan and is checked on load", async ({
  page,
}) => {
  await page.goto("/evalsense/presets");
  await page.evaluate((answers) => {
    const summary = { activeStepId: "summary", answers };
    localStorage.setItem(
      "llmEvalGuideState",
      JSON.stringify({
        ...summary,
        selectedMethodIds: ["g-eval"],
      }),
    );
    localStorage.setItem(
      "llmEvalPresetToLoad",
      JSON.stringify({
        ...summary,
        selectedMethodIds: ["accuracy"],
      }),
    );
  }, classification);
  await page.goto("/evalsense/guide");
  await expect(page.getByText("No methods selected.")).toBeVisible();
  await expect.poll(() => savedSelections(page)).toEqual([]);
  expect(
    await page.evaluate(() => localStorage.getItem("llmEvalPresetToLoad")),
  ).toBeNull();
});

test("editing a reference-based preset keeps G-Eval across reloads", async ({
  page,
}) => {
  await page.goto("/evalsense/presets");
  await page
    .locator(".MuiCard-root")
    .filter({ hasText: "Reference-Based Summarisation" })
    .getByRole("button", { name: "Load Preset" })
    .click();
  await expect(page.getByText("Suggested Evaluation Methods")).toBeVisible();
  await expect
    .poll(() => savedSelections(page))
    .toEqual(["bertscore", "rouge-l", "g-eval"]);
  await page.getByRole("button", { name: "Back", exact: true }).click();
  await page.getByText("No", { exact: true }).click();
  await page.getByRole("button", { name: "Next" }).click();
  await page.getByRole("button", { name: "Next" }).click();
  await expect(page.getByText("Evaluation Plan Summary")).toBeVisible();
  await page.reload();
  await expect(page.getByText("• G-Eval", { exact: true })).toBeVisible();
  await expect(page.getByText(/• (BERTScore|ROUGE-L)/)).toHaveCount(0);
  await expect.poll(() => savedSelections(page)).toEqual(["g-eval"]);
});
