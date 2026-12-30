import { expect, test, type Page } from "@playwright/test";

const success = "All specified qualities and risks appear to be addressed";

function button(page: Page, name: string) {
  return page.getByRole("button", { name, exact: true });
}

function methodCard(page: Page, name: string) {
  return page.locator(".MuiCard-root").filter({
    has: page.getByRole("heading", { name, exact: true }),
  });
}

test.beforeEach(async ({ page }) => {
  await page.goto("/evalsense/guide");
  const next = button(page, "Next");
  await next.click();
  await page.getByText("Text Classification", { exact: true }).click();
  await next.click();
  await next.click(); // Leave risks unrated.
  await page
    .locator('input[name="importance-correctness"][value="5"]')
    .press("Space");
  await next.click();
  await page.getByText("Yes", { exact: true }).click();
  await next.click();
  await methodCard(page, "Accuracy")
    .getByRole("button", { name: "Select", exact: true })
    .click();
  await next.click();
  await expect(page.getByText("• Accuracy", { exact: true })).toBeVisible();
  await expect(page.getByText(success)).toBeVisible();

  await button(page, "Back").click(); // Suggestions
  await button(page, "Back").click(); // References
});

async function expectAccuracyRemoved(page: Page) {
  await expect(page.getByText("Suggested Evaluation Methods")).toBeVisible();
  await expect(methodCard(page, "Accuracy")).toHaveCount(0);
  await button(page, "Next").click();
  await expect(page.getByText("No methods selected.")).toBeVisible();
  await expect(
    page.getByText("• Quality: Correctness", { exact: true }),
  ).toBeVisible();
  await expect(page.getByText(success)).toHaveCount(0);
}

test("withdrawing references removes Accuracy from the plan", async ({
  page,
}) => {
  await page.getByText("No", { exact: true }).click();
  await button(page, "Next").click();
  await expectAccuracyRemoved(page);

  // Restoring references makes Accuracy available again without selecting it.
  await button(page, "Back").click();
  await button(page, "Back").click();
  await page.getByText("Yes", { exact: true }).click();
  await button(page, "Next").click();
  await expect(
    methodCard(page, "Accuracy").getByRole("button", {
      name: "Select",
      exact: true,
    }),
  ).toBeVisible();
});

test("changing task removes Accuracy even with references", async ({
  page,
}) => {
  const back = button(page, "Back");
  await back.click(); // Qualities
  await back.click(); // Risks
  await back.click(); // Task
  await page.getByText("Summarisation", { exact: true }).click();
  const next = button(page, "Next");
  await next.click();
  await next.click();
  await next.click();
  await expect(
    page.locator('input[name="q_references"][value="yes"]'),
  ).toBeChecked();
  await next.click();
  await expectAccuracyRemoved(page);
});
