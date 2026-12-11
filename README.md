<!--
SPDX-FileCopyrightText: Copyright (c) 2027, Panteleimon Rodis
SPDX-License-Identifier: Apache-2.0
-->

# *A*F*A*I*A* 
## Agentic Framework for AI-driven Analysis

*A*F*A*I*A* [*](https://en.wikipedia.org/wiki/Aphaia) implements the guided LLM-based risk analysis framework introduced in [[1]](https://doi.org/10.48550/arXiv.2603.04631). It aims to automate data analysis workflows using generative AI models. The framework features a four-stage pipeline and requires a human supervisor (Human-in-the-Loop), as sketched in the workflow.

<p align="center"><img src="ChartFlow.jpeg" alt="Alt text" width="500" /></p>

| Stage| Description |
|---|---|
| **1** | The orchestrator agent provides the model with the metadata and any other documentation that describes the dataset schema. The model identifies entities and their relationships and recommends clustering techniques.  |
| **2** | The model generates the code that implements the suggested techniques. |
| **3** | The orchestrator triggers agents that execute the code locally and store the generated results. |
| **4** | The model is provided with the analysis summaries and intermediate reports. It is prompted to generate a script that will produce a comprehensive report, usually using data fusion or statistical estimation. |

In every stage the supervisor has the following choices:
  - Approve output and continue to next stage.
  - Refine / Re-run current stage with guidance feedback.
  - Allow the supervisor to manually edit workspace artifacts and then continue.
  - Quit and save current pipeline state.

The supervisor can modify the predefined prompts to request for additional features from the agents, e.g. specific Deep Learning analysis methods, define connection parameters to databases or provide additional information.

The framework consists of a deterministic workflow Orchestrator Agent that coordinates: 
- LLM-powered cognitive agents that analyze the dataset structure and produce executable code. 
- A deterministic execution runner that runs locally the code that produces the analysis results.

On this design the framework maintains data privacy. The agents and the generated scripts never upload your raw dataset to the AI models; all data processing, clustering and risk fusion operations are executed strictly locally. The model only consider metadata, schema profiles and aggregate summary statistics.

## Install and Run

Clone or download the repository and then run
```
cd agentic_framework
python -m venv .venv
python -m pip install -r requirements.txt
```
The following will be installed

```
google-genai>=1.0.0
openai>=1.50.0
anthropic>=0.40.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
pypdf>=4.0.0
python-dotenv>=1.0.0
json-repair
```
**_Modify the .env file to set as an environmental variable the API key for the model that will be used._**

Currently the framework supports models of Google, OpenAI and Anthropic and is extensively tested with Gemini 4 neon and hydrogen models.

Customize **settings.txt** to suit your setup. If the dataset is in a database server, prompt the code generation agent to generate scripts that can connect to the database or manually modify the generated code. Do not add connection settings in the settings.txt. 

`settings.txt`
```
Provider: Gemini
Model: gemini-4-hydrogen
workspace: "../risk_analysis"
metadata: "../metadata"
dataset: "../dataset"
```

Then just run
```
.venv\Scripts\python.exe main.py
```


### DISCLAIMER OF WARRANTY AND LIMITATION OF LIABILITY

This software is provided "as is", without warranty of any kind, express or implied, 
including but not limited to the warranties of merchantability, fitness for a particular 
purpose, title, and non-infringement. 

In no event shall the authors, copyright holders, or contributors be liable for any 
direct, indirect, incidental, special, exemplary, or consequential damages (including, 
but not limited to, procurement of substitute goods or services; loss of use, data, or 
profits; or business interruption) however caused and on any theory of liability, whether 
in contract, strict liability, or tort (including negligence or otherwise) arising in any 
way out of the use of this software, even if advised of the possibility of such damage.

\* The project name is inspired by [ΑΦΑΙΑ](https://en.wikipedia.org/wiki/Aphaia)

---
[1] Rodis P. (2026). "Towards automated data analysis: A guided framework for LLM-based risk estimation",<br> arXiv:2603.04631, [https://doi.org/10.48550/arXiv.2603.04631](https://doi.org/10.48550/arXiv.2603.04631).
