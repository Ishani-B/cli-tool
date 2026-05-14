/**
 * gemcode VS Code extension.
 *
 * keeps it simple: each command opens (or reuses) a dedicated terminal panel
 * and runs the corresponding gemcode cli command in the project root.
 *
 * we don't build a webview or custom UI — the rich terminal output from the
 * python package looks fine in vscode's integrated terminal and means we don't
 * have to duplicate any rendering logic here.
 */

import * as vscode from "vscode";
import * as path from "path";

// the name shown in vscode's terminal dropdown for our panel
const TERMINAL_NAME = "gemcode";

/**
 * get or create the gemcode terminal, always pointed at the workspace root.
 * reuses an existing terminal if one is still alive so we don't spawn a new
 * panel on every command invocation.
 */
function getTerminal(cwd: string): vscode.Terminal {
  // check if a gemcode terminal already exists and is still alive
  const existing = vscode.window.terminals.find((t) => t.name === TERMINAL_NAME);
  if (existing) {
    return existing;
  }
  return vscode.window.createTerminal({
    name: TERMINAL_NAME,
    cwd,
  });
}

/**
 * resolve the workspace root to use as the cwd for gemcode commands.
 * if multiple workspace folders are open, use the one containing the active
 * editor file, falling back to the first folder.
 */
function getWorkspaceRoot(): string | undefined {
  const folders = vscode.workspace.workspaceFolders;
  if (!folders || folders.length === 0) {
    return undefined;
  }

  // try to find the workspace folder that contains the active file
  const activeFile = vscode.window.activeTextEditor?.document.uri;
  if (activeFile) {
    const containing = vscode.workspace.getWorkspaceFolder(activeFile);
    if (containing) {
      return containing.uri.fsPath;
    }
  }

  return folders[0].uri.fsPath;
}

/**
 * run a gemcode cli command in the terminal.
 * shows the terminal so the user can see output and interact with prompts.
 */
function runGemcode(command: string): void {
  const root = getWorkspaceRoot();
  if (!root) {
    vscode.window.showErrorMessage(
      "gemcode: no workspace folder open. open a project folder first."
    );
    return;
  }

  const terminal = getTerminal(root);
  terminal.show(true); // true = don't steal focus from the editor
  terminal.sendText(`gemcode ${command}`);
}

export function activate(context: vscode.ExtensionContext): void {
  // gemcode chat — the main command, bound to cmd+shift+g
  context.subscriptions.push(
    vscode.commands.registerCommand("gemcode.chat", () => {
      runGemcode("chat");
    })
  );

  // gemcode init — index the current project from scratch
  context.subscriptions.push(
    vscode.commands.registerCommand("gemcode.init", () => {
      runGemcode("init");
    })
  );

  // gemcode reindex — incremental update for changed files
  context.subscriptions.push(
    vscode.commands.registerCommand("gemcode.reindex", () => {
      runGemcode("reindex");
    })
  );

  // gemcode doctor — check setup and print fix commands
  context.subscriptions.push(
    vscode.commands.registerCommand("gemcode.doctor", () => {
      runGemcode("doctor");
    })
  );
}

export function deactivate(): void {
  // nothing to clean up — terminals are managed by vscode's lifetime
}
