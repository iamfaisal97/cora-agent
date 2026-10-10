export type BaseSuggestionIconId =
  | "weather"
  | "code"
  | "write"
  | "analyze"
  | "brainstorm"
  | "search"
  | "document"
  | "help";

export type BaseThemePresetId =
  | "assistantDark"
  | "assistantLight"
  | "neutralDark"
  | "neutralLight";

export type BaseTheme = {
  preset: BaseThemePresetId;
  accent: string;
  background: string;
  surface: string;
  text: string;
};

export type ResolvedBaseConfig = {
  brandTheme: BaseTheme;
  assistant: {
    appName: string;
    welcome: {
      headline: string;
      body: string;
    };
    labels: {
      composerPlaceholder: string;
      newThread: string;
      newChat: string;
    };
    suggestionGroups: Array<{
      id: string;
      label: string;
      icon: BaseSuggestionIconId;
      options: Array<{
        label: string;
        prompt: string;
        flowId?: string;
      }>;
    }>;
    slashCommands: Array<{
      id: string;
      description: string;
      icon: "FileText" | "Languages" | "Globe" | "HelpCircle";
    }>;
    tools: Array<{
      id: string;
      displayName: string;
      aiDescription: string;
      rendererType: "generic";
    }>;
  };
};

export const defaultBaseConfig = {
  "brandTheme": {
    "preset": "assistantDark",
    "accent": "#f2f2f2",
    "background": "#0d0d0d",
    "surface": "#171717",
    "text": "#f5f5f5"
  },
  "assistant": {
    "appName": "CORA",
    "welcome": {
      "headline": "Hi! I am CORA. How can I help you today?",
      "body": ""
    },
    "labels": {
      "composerPlaceholder": "Ask CORA anything...",
      "newThread": "New thread",
      "newChat": "New chat"
    },
    "suggestionGroups": [
      {
        "id": "general-assistance",
        "label": "Try asking",
        "icon": "document",
        "options": [
          {
            "label": "Termination for convenience",
            "prompt": "Which contracts allow termination for convenience, and what notice is required?"
          },
          {
            "label": "Source code escrow",
            "prompt": "Which contracts have source code escrow provisions?"
          },
          {
            "label": "Compare renewal terms",
            "prompt": "Compare the renewal terms across contracts."
          },
          {
            "label": "Tell me about IBM",
            "prompt": "Tell me about IBM contracts."
          }
        ]
      }
    ],
    "slashCommands": [],
    "tools": []
  }
} satisfies ResolvedBaseConfig;
