# Research

## How projects are checked in hiring today

Today recruiting a person from thousands of application for a role has become difficult. Recruiters don't have enough time to check all the applications so they just check the resume keywords and README.md rather than seeing actual git commits, repo build .

Today's time interview questions are also like to explain your project or your hardest bug which can be easily handled by just reading README or by using live AI tools without knowing the actual process.Take home tasks can be done easily by these AI tools.

Taking only coding test does not give scalability of resume project or using that outsourced and async video.A normal LLM bot can also ask the question but ask questions around the resume and can be fooled by any person speaking confident english and can be broken from prompt injection.

HackerRank for coding test is fast and reliable but can't tell whether the candidate has made the repo by own or not.

CoderPad for live code and debugging but can't verify old github repos.

Karat(outsourced human interviews) it gives fixed rubric and structured process but it is very costly.

micro1 is for resume text but can be fooled by the prompt injection.

## Where current tools lags

It only see the resume not the claims whether the qualifications written match from their actual branch, code etc it does not verify.It is easy to copy paste the answer of the question from AI tools but to explain why the commit is changed, why code broken or any condition it is difficult to answer.Giving preferance to polished english speaking rather than broken english actual candidate. There are some security issues that can hack the AI interviewers by prompt injection and unfair ranking along with it.

## Methods for the problem

I have worked under the system constraints following the rules and methods for  offline T4 GPU (16 GB VRAM), 20s per turn, and considering the limit of 10 question.

Instead of just seeing resume or README and auto rejecting by seeing only git commit because sometimes real developer also squashes all commit into one commit or there can be problem of 0/1 commit in repo.

Giving whole repo in LLM as prompt that slows down the model i use start() from which using python i extract static code + git forensics (git diff hunks, file history, build log errors, Python AST + multi-language functions, cross-file calls, untested functions and filter for junk/minified files).

Here i can't just put the whole repo in local 7B model prompt because the context is smaller and it slows down the model so i use the 'BM25 search' which gives the code snippet to the model for only active question and matching with candidate's answer. Here if the real developer talks about the files different from question then also BM25 verifies that file.

I observed that problem of just asking generic questions or that fixed list(10 question limit) and generating response from model in every turn slow down the suggest() process. I decided to make question from real evidence during start() regarding function call, code fail, commit changes or change in output by changing operator(> to >=) and also ask the trap questions that are not in the main branch code to verify the bluffing candidate.

When candidate give vague or incomplete answer to question i ask some follow up question before moving next and when interviewer have confidence in one then it can move to next topic or question and when enough evidence gathered stop the session early in ai_only mode.

Problem: (1) By just seeing keyword matching the smart candidate can escape by giving real files name and rule pass the candidate.

(2) LLM/7B model generate the score from 1 to 4 by seeing fluent english. Using LLM result in hallucination and ranking from LLM is quite slow and order dependent . I use the "Two-speed judge" process here first 'python' rules run in milliseconds  (catch traps, language conflict, SQL DESC inversion, cross-turn contradictions and stops injection) and run the (Qwen2.5-Coder-7B-Instruct) during technical answer(llama.cpp, temperature=0).

I have not used cloud APIs because the rule requires the offline model and risk of privacy for private repo. 

Here in two-speed judge i don't run LLM for trivial answer or trap as it results in waste of time and local 7B model hallucinate for this easy cases.

Does not get the score from model instead gives 1 liner reason and yes/no flags(contradicts_repo, explained_mechanism, etc.) to JSON and to calculate level 1-4 from python.

Here the simple English regex's security fails because simple regex can easily bypass by giving instruction in 'Base64', invisible zero-width characters, writing special tokens (<|im_end|>).

So Normalise the untrusted text to <untrusted_data> tags and remove the PII(name, email) for security reasons. I use python for ranking that give 'must-have requirements' 2*weight and shrink the less evidence scores, uses the project ratio so that (4 weak project would not overcome 1 strong technical project) and give clear flag to 'Inconclusive' candidates.

## What I noticed while watching sample candidates

What i have seen during real observation in candidates (candidate_01 to candidate_06) is the emberkv in candidate_06 had actual build failure(core.hpp: No such file or directory) which is difficult to catch for normal resume-based interviewer but seeing the build log i can make a sharp ownership question.

The claims in the resume of candidate_04 during repo inspection was contradicted that shows that the check is necessary for claim vs code.

I also observed by seeing Multi-language repos (Python, JavaScript, C++, Java) that the python AST only is not that sufficient so that the fallback parsing and junk-file filter is required.

Alone local model is not enough due to smaller context, bias in english fluency, and slow so i decided to pair this local model with python rules and retrivals.
