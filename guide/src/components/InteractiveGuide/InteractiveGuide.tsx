import { useState, useEffect } from "react";
import Box from "@mui/material/Box";
import Stepper from "@mui/material/Stepper";
import Button from "@mui/material/Button";
import Typography from "@mui/material/Typography";
import CircularProgress from "@mui/material/CircularProgress";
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
  loadAndClearPreset,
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
import { GuideAnswers } from "@site/src/types/evaluation.types";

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

const initialState = {
  activeStepId: questionnaireData.initial_question,
  answers: {},
  selectedMethodIds: [],
  suggestionsData: {
    filteredMethods: [],
    desiredQualities: [],
    desiredRisks: [],
  },
};

// Lazy initialization function for state
const initializeGuideState = () => {
  // Check if we're in a browser environment
  if (typeof window === "undefined") {
    return initialState;
  }

  const presetState = loadAndClearPreset();

  if (presetState) {
    if (presetState.activeStepId === "suggestions") {
      const results = filterAndRankMethods(presetState.answers);
      presetState.suggestionsData = results;
    }

    return { ...initialState, ...presetState };
  }

  const loadedState = loadGuideState();
  return loadedState || initialState;
};

export default function InteractiveGuide() {
  const [guideState, setGuideState] = useState(initializeGuideState);

  const { activeStepId, answers, selectedMethodIds, suggestionsData } =
    guideState;

  const [isLoadingSuggestions, setIsLoadingSuggestions] = useState(false);
  const [showResetConfirm, setShowResetConfirm] = useState(false);

  const activeStepIndex = steps.findIndex((step) => step.id === activeStepId);
  const currentQuestionConfig = getQuestionConfig(activeStepId);

  const updateState = (newState) => {
    setGuideState((prevState) => ({ ...prevState, ...newState }));
  };

  useEffect(() => {
    saveGuideState({
      activeStepId,
      answers,
      selectedMethodIds,
      suggestionsData,
    });
  }, [activeStepId, answers, selectedMethodIds, suggestionsData]);

  const handleAnswerChange = (
    questionId: string,
    answer: GuideAnswers[string],
  ) => {
    setGuideState((previous) => {
      const answers = { ...previous.answers, [questionId]: answer };
      const selectedMethods = getEligibleSelections(
        answers,
        previous.selectedMethodIds,
      );
      return {
        ...previous,
        answers,
        selectedMethodIds: selectedMethods.map((method) => method.id),
      };
    });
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
      if (nextStepId === "suggestions") {
        setIsLoadingSuggestions(true);
        // Calculate suggestions before moving to the step
        const results = filterAndRankMethods(answers);
        updateState({
          suggestionsData: results,
          activeStepId: nextStepId,
        });
        setIsLoadingSuggestions(false);
      } else {
        setActiveStepId(nextStepId);
      }
    }
  };

  const handleBack = () => {
    if (activeStepIndex > 0) {
      setActiveStepId(steps[activeStepIndex - 1].id);
    }
  };

  const renderStepContent = () => {
    if (isLoadingSuggestions) {
      return (
        <Box sx={{ display: "flex", justifyContent: "center", p: 3 }}>
          <CircularProgress />
        </Box>
      );
    }

    switch (activeStepId) {
      case "welcome":
        return <WelcomeStep />;
      case "suggestions":
        // If we somehow reach suggestions without data, show loading
        if (suggestionsData.filteredMethods.length === 0) {
          return (
            <Box sx={{ display: "flex", justifyContent: "center", p: 3 }}>
              <CircularProgress />
            </Box>
          );
        }
        return (
          <SuggestionStep
            suggestedMethods={suggestionsData.filteredMethods}
            desiredQualities={suggestionsData.desiredQualities}
            desiredRisks={suggestionsData.desiredRisks}
            selectedMethodIds={selectedMethodIds}
            onSelectMethod={handleSelectMethod}
          />
        );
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
