import { useState, useEffect } from "react";
import Box from "@mui/material/Box";
import Stepper from "@mui/material/Stepper";
import Button from "@mui/material/Button";
import Typography from "@mui/material/Typography";
import questionnaireData from "@site/src/data/questionnaire.json";
import QuestionStep from "../QuestionStep/QuestionStep";
import SuggestionStep from "../SuggestionStep/SuggestionStep";
import SummaryReport from "@site/src/components/SummaryReport/SummaryReport";
import WelcomeStep from "../WelcomeStep/WelcomeStep";
import {
  filterAndRankMethods,
  getEligibleSelections,
} from "@site/src/utils/evaluationLogic";
import {
  saveGuideState,
  loadGuideState,
  clearGuideState,
  loadPreset,
  clearPreset,
} from "@site/src/utils/localStorage";
import {
  Alert,
  IconButton,
  Step,
  StepLabel,
  Tooltip,
  Snackbar,
} from "@mui/material";
import ReplayIcon from "@mui/icons-material/Replay";
import { GuideAnswers, GuideState } from "@site/src/types/evaluation.types";

const getQuestionConfig = (qId) => questionnaireData.questions[qId];

const steps = [
  { id: "welcome", label: "Welcome" },
  { id: "q_task_type", label: "Task" },
  { id: "q_risks", label: "Risks" },
  { id: "q_qualities", label: "Qualities" },
  { id: "q_references", label: "References" },
  { id: "suggestions", label: "Suggestions" },
  { id: "summary", label: "Summary" },
];

const initialState: GuideState = {
  activeStepId: questionnaireData.initial_question,
  answers: {},
  selectedMethodIds: [],
};

// Old saved plans can include suggestions computed for different answers.
// Retain the user's choices, then derive suggestions from the current catalogue.
function revalidatePlan({
  activeStepId = initialState.activeStepId,
  answers = {},
  selectedMethodIds = [],
}: Partial<GuideState>): GuideState {
  return {
    activeStepId,
    answers,
    selectedMethodIds: getEligibleSelections(answers, selectedMethodIds).map(
      (method) => method.id,
    ),
  };
}

function initializeGuideState(): GuideState {
  return revalidatePlan(loadPreset() ?? loadGuideState() ?? initialState);
}

export default function InteractiveGuide() {
  const [guideState, setGuideState] = useState(initializeGuideState);

  const { activeStepId, answers, selectedMethodIds } = guideState;

  const [showResetConfirm, setShowResetConfirm] = useState(false);

  const activeStepIndex = steps.findIndex((step) => step.id === activeStepId);
  const currentQuestionConfig = getQuestionConfig(activeStepId);

  const updateState = (newState: Partial<GuideState>) => {
    setGuideState((prevState) => ({ ...prevState, ...newState }));
  };

  useEffect(() => {
    // A render may be retried before React commits the initial state.
    clearPreset();
  }, []);

  useEffect(() => {
    saveGuideState(guideState);
  }, [guideState]);

  const handleAnswerChange = (
    questionId: string,
    answer: GuideAnswers[string],
  ) => {
    setGuideState((previous) =>
      revalidatePlan({
        ...previous,
        answers: { ...previous.answers, [questionId]: answer },
      }),
    );
  };

  const handleSelectMethod = (methodId) => {
    updateState({
      selectedMethodIds: selectedMethodIds.includes(methodId)
        ? selectedMethodIds.filter((id) => id !== methodId)
        : [...selectedMethodIds, methodId],
    });
  };

  const setActiveStepId = (newStepId) => {
    updateState({ activeStepId: newStepId });
  };

  const handleReset = () => {
    clearGuideState();
    setGuideState(initialState);
    setShowResetConfirm(true);
  };

  const handleNext = () => {
    let nextStepId = null;
    if (currentQuestionConfig?.next) {
      nextStepId = currentQuestionConfig.next;
    } else if (activeStepId === "suggestions") {
      nextStepId = "summary";
    } else if (activeStepId === "summary") {
      console.log("Final Plan:", { answers, selectedMethodIds });
      return;
    }

    if (nextStepId) {
      setActiveStepId(nextStepId);
    }
  };

  const handleBack = () => {
    if (activeStepIndex > 0) {
      setActiveStepId(steps[activeStepIndex - 1].id);
    }
  };

  const renderStepContent = () => {
    switch (activeStepId) {
      case "welcome":
        return <WelcomeStep />;
      case "suggestions": {
        const suggestionsData = filterAndRankMethods(answers);
        return (
          <SuggestionStep
            suggestedMethods={suggestionsData.filteredMethods}
            desiredQualities={suggestionsData.desiredQualities}
            desiredRisks={suggestionsData.desiredRisks}
            selectedMethodIds={selectedMethodIds}
            onSelectMethod={handleSelectMethod}
          />
        );
      }
      case "summary":
        return (
          <SummaryReport
            answers={answers}
            selectedMethodIds={selectedMethodIds}
          />
        );
      default:
        if (currentQuestionConfig) {
          return (
            <QuestionStep
              questionConfig={currentQuestionConfig}
              currentAnswer={answers[activeStepId]}
              onChange={(answer) => handleAnswerChange(activeStepId, answer)}
              allAnswers={answers}
            />
          );
        }
        return <Typography>Configuration Error or Unknown Step</Typography>;
    }
  };

  return (
    <Box sx={{ width: "100%" }}>
      <Snackbar
        open={showResetConfirm}
        autoHideDuration={5000}
        onClose={() => setShowResetConfirm(false)}
        anchorOrigin={{ vertical: "top", horizontal: "center" }}
      >
        <Alert
          onClose={() => setShowResetConfirm(false)}
          severity="info"
          variant="filled"
          sx={{ width: "100%" }}
        >
          Progress has been reset.
        </Alert>
      </Snackbar>

      <Stepper
        activeStep={activeStepIndex}
        alternativeLabel
        sx={{ mb: 3, mt: 2 }}
      >
        {steps.map((step) => (
          <Step key={step.id}>
            <StepLabel>{step.label}</StepLabel>
          </Step>
        ))}
      </Stepper>

      <Box sx={{ mt: 2, mb: 1, minHeight: "250px" }}>{renderStepContent()}</Box>

      <Box
        sx={{
          display: "flex",
          flexDirection: "row",
          pt: 2,
          alignItems: "center",
        }}
      >
        <Button
          color="inherit"
          disabled={activeStepIndex === 0}
          onClick={handleBack}
          sx={{ mr: 1 }}
        >
          Back
        </Button>

        <Tooltip title="Reset Progress" arrow>
          <IconButton onClick={handleReset} color="warning" size="small">
            <ReplayIcon />
          </IconButton>
        </Tooltip>

        <Box sx={{ flex: "1 1 auto" }} />
        <Button
          onClick={handleNext}
          disabled={
            currentQuestionConfig &&
            currentQuestionConfig.type === "single-select" &&
            !answers[activeStepId]
          }
        >
          {activeStepId === "summary" ? "Finish" : "Next"}
        </Button>
      </Box>
    </Box>
  );
}
