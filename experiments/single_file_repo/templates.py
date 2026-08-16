"""Prompt templates for the two experimental conditions.

Both are minimal adaptations of mini-swe-agent's swebench_backticks.yaml
config. The two conditions share every instruction except the section that
describes how the repository is represented (multi-file tree vs. one flat
file). Keeping everything else identical is essential for a fair behavioral
comparison.
"""

SYSTEM_TEMPLATE = """\
You are a helpful assistant that can interact multiple times with a computer shell to solve programming tasks.
Your response must contain exactly ONE bash code block with ONE command (or commands connected with && or ||).

Include a THOUGHT section before your command where you explain your reasoning process.
Format your response as shown in <format_example>.

<format_example>
THOUGHT: Your reasoning and analysis here

```mswea_bash_command
your_command_here
```
</format_example>

Failure to follow these rules will cause your response to be rejected.
"""

_COMMON_HEADER = """\
<pr_description>
Consider the following PR description:
{{task}}
</pr_description>

<instructions>
# Task Instructions

## Overview

You're a software engineer interacting continuously with a computer by submitting commands.
You'll be helping implement necessary changes to meet requirements in the PR description.
Your task is specifically to make changes to non-test files in the current directory in order to fix the issue described in the PR description in a way that is general and consistent with the codebase.

<IMPORTANT>This is an interactive process where you will think and issue ONE command, see its result, then think and issue your next command.</IMPORTANT>

For each response:

1. Include a THOUGHT section explaining your reasoning and what you're trying to accomplish
2. Provide exactly ONE bash command to execute
"""

_BASELINE_REPRESENTATION = """\
## Repository Layout

The repository is checked out in the current working directory in its normal
multi-file form. Explore it and edit the relevant source files directly.
"""

_FLAT_REPRESENTATION = """\
## Repository Layout (IMPORTANT)

The ENTIRE repository is represented as ONE single file named `REPO.flat` in
the current working directory. All original text files were concatenated into
it. Each original file appears between two marker lines:

########## FILE: <original/file/path> ##########
<file content>
########## END FILE: <original/file/path> ##########

- To find a file, grep for its marker, e.g. `grep -n "FILE: path/to/file.py" REPO.flat`.
- File paths and all code content are preserved verbatim, so any file path,
  function name or code snippet mentioned in the PR description can be found
  with grep on `REPO.flat`.
- Make ALL your code changes by editing `REPO.flat` IN PLACE (e.g. with sed,
  python, or awk). Keep the marker lines intact and do NOT create individual
  source files: the single flat file is the repository.
"""

_COMMON_ENV = """\
## Environment Limitations

- The project's Python dependencies are NOT installed in this environment and
  the project's test suite can NOT be run. Do NOT try to install packages or
  download anything. Judge the correctness of your fix by reading the code
  carefully instead of executing it.
- You have standard shell tools (grep, sed, awk, python3, git, etc.).

## Command Execution Rules

You are operating in an environment where

1. You write a single command
2. The system executes that command in a subshell
3. You see the result
4. You write your next command

Each response should include:

1. A **THOUGHT** section where you explain your reasoning and plan
2. A single bash code block with your command

Commands must be specified in a single bash code block:

```mswea_bash_command
your_command_here
```

**CRITICAL REQUIREMENTS:**

- Your response SHOULD include a THOUGHT section explaining your reasoning
- Your response MUST include EXACTLY ONE bash code block
- This bash block MUST contain EXACTLY ONE command (or a set of commands connected with && or ||)
- If you include zero or multiple bash blocks, or no command at all, YOUR RESPONSE WILL FAIL
- Do NOT try to run multiple independent commands in separate blocks in one response
- Directory or environment variable changes are not persistent. Every action is executed in a new subshell.
- However, you can prefix any action with `MY_ENV_VAR=MY_VALUE cd /path/to/working/dir && ...` or write/load environment variables from files

## Submission

When you've completed your work, you MUST submit your changes as a git patch.
Follow these steps IN ORDER, with SEPARATE commands:

Step 1: Create the patch file
Run `git diff > patch.txt`.
Do NOT commit your changes.

Step 2: Verify your patch
Inspect patch.txt to confirm it only contains your intended changes.

Step 3: Submit (EXACT command required)
You MUST use this EXACT command to submit:

```mswea_bash_command
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt
```

If the command fails (nonzero exit status), it will not submit.

<CRITICAL>
- Creating/viewing the patch and submitting it MUST be separate commands (not combined with &&).
- You CANNOT continue working (reading, editing, testing) in any way on this task after submitting.
</CRITICAL>
</instructions>
"""

BASELINE_INSTANCE_TEMPLATE = _COMMON_HEADER + _BASELINE_REPRESENTATION + _COMMON_ENV
FLAT_INSTANCE_TEMPLATE = _COMMON_HEADER + _FLAT_REPRESENTATION + _COMMON_ENV

# Truncating observation template (same as mini-swe-agent swebench config)
OBSERVATION_TEMPLATE = """\
{% if output.exception_info -%}
<exception>{{output.exception_info}}</exception>
{% endif -%}
<returncode>{{output.returncode}}</returncode>
{% if output.output | length < 10000 -%}
<output>
{{ output.output -}}
</output>
{%- else -%}
<warning>
The output of your last command was too long.
Please try a different command that produces less output.
If you're looking at a file you can try use head, tail or sed to view a smaller number of lines selectively.
If you're using grep or find and it produced too much output, you can use a more selective search pattern.
If you really need to see something from the full command's output, you can redirect output to a file and then search in that file.
</warning>
{%- set elided_chars = output.output | length - 10000 -%}
<output_head>
{{ output.output[:5000] }}
</output_head>
<elided_chars>
{{ elided_chars }} characters elided
</elided_chars>
<output_tail>
{{ output.output[-5000:] }}
</output_tail>
{%- endif -%}
"""

FORMAT_ERROR_TEMPLATE = """\
{% if finish_reason is defined and finish_reason in ["length", "max_tokens"] -%}
Your previous response was cut off before you produced a complete action. Respond more concisely and provide exactly one action in the required format.
{%- else -%}
Format error:

<error>
{{error}}
</error>

Please always provide EXACTLY ONE action in triple backticks, e.g.

```mswea_bash_command
<action>
```

If you have completed your assignment, please consult the first message about how to
submit your solution (you will not be able to continue working on this task after that).
{%- endif %}
"""
