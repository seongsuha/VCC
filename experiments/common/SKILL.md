# Evolving a video research agent

There is a system that answers questions about a corpus of {sport} games. It is called the agent: it
reads the corpus with a tool, reasons about what it finds, and produces an answer.

Your job is to make it better, one coherent idea at a time.

---

# What happens in one iteration

You are one step in a loop that repeats.

1. **You read** `feedback.md` — what was tried before this, and how it scored. On the first iteration
   there is nothing but the starting system.
2. **You write one candidate**: a new version of the agent, as a single Python file, plus a short
   description of what you changed.
3. **The loop checks it** — that it imports, that it has the right shape, that the description is
   there. If a check fails you are told exactly what failed and you get another attempt straight away,
   in the same place. **An attempt after a failure repairs the candidate that failed — it is not a
   second idea.** If what failed means the idea cannot run here at all, say that in the theme rather
   than quietly replacing it. Nothing is scored until the checks pass.
4. **The loop runs your candidate** over a set of questions and scores the answers. This happens after
   you have finished, so you never see it.
5. **The loop evaluates your candidate** and decides whether it is retained for future evolution.
   A later iteration may or may not descend from it.

So a candidate is a version of the agent. An iteration is one candidate. The loop decides when to stop.

**Two things are required of you every time.** Produce exactly one candidate — not zero, not two. And
never write that the work is finished, that the frontier is optimal, or that no further improvement is
possible; whether to continue is not your decision. If what you have been trying is not working, change
what you are trying.

---

# What you write

Two files, in a directory the loop names for you.

### `candidates/iter_NNN/candidate.py`

One Python file containing **exactly one** class, which must be an agent class. It must have a
representation set and a `predict` method — inheriting either is fine.

**Which class to subclass is your substrate's, and its reference gives the minimal candidate.** Each
substrate sets its own starting class, because that class carries the system prompt and the
representation written for that substrate. Subclassing a different substrate's, or the generic base a
substrate derives from, hands the agent instructions about equipment it may not have.

Two subclasses in one file is rejected, because then there is no answer to which one gets evaluated.
An imported base class is not one of yours, so subclassing a starting class is fine. And a candidate
cannot be split across several files — one file is what runs.

### `candidates/iter_NNN/proposal.json`

```json
{
  "theme": "one sentence, in your own words, saying what this candidate changes",
  "rebuild": false,
  "expected": "what you think will happen, and why"
}
```

`feedback.md` says whether you also name a `parent` here. When it offers you a choice, the candidate
you name is the one yours is a change to, and naming one it does not offer is refused.

`rebuild` is `true` if the corpus side has to be made again for your candidate to work — that is, if
you changed what your substrate's build produces. `false` if your candidate runs against what already
exists, which is what your parent produced, or the run's own if no candidate before you made one. What
a build produces differs between substrates; your substrate's reference says what its is.

**If `rebuild` is true, name your representation for what it does.** Your build's artifacts are its
own — nothing you call them can collide with another candidate's or with what the run already uses —
so the name is not a correctness requirement. It is what your arrangement of the corpus is called, and
a representation that produces something different is a different representation.

---

# The system you are changing

Four parts. Your candidate can reach all of them.

**The agent** — `harness/agent.py`, and your substrate's own starting class. Answers one question. It
holds a system prompt, a set of tools, and a loop that alternates between calling a tool and thinking
about what came back, until it has an answer or runs out of turns. The prompt, the loop's control
flow, and how context is carried from one turn to the next are all part of the agent, and all of them
are yours to change.

The execution budget is fixed and is part of the research problem. Do not optimize only for whether
information can eventually be recovered; consider how the candidate allocates its limited research
effort.

**The representation** — `representations/<substrate>/`. Decides what the corpus becomes and how the
agent reaches it, and which tools the agent is handed. `representations/base.py` describes the seams
every substrate implements.

**The tools** — `tools/`, and whichever of them your substrate hands the agent. A tool's description
and its parameter schema are sent to the model, so **the agent only knows about what those describe.**
Anything reachable but named nowhere in a schema cannot be asked for and will never come back.

**Research skills** — named, reusable procedures for reasoning about evidence, written so that they do
not depend on the tools or the representation that carry them out. A candidate can add, rewrite, or
remove skills, and the resulting repertoire is inherited through its lineage. Skills are part of what
can evolve, alongside the agent, representation, and tools. The detailed declaration, inheritance, and
activation rules are described in **Research skills** below.

**The model the agent uses is fixed.** It is not yours to change.

**What each substrate actually provides is in its own reference**, at
`representations/<substrate>/REFERENCE.md`: what it is, what its build produces, how the agent reaches
the corpus, the levers it has, and the minimal candidate to start from. Read the one for the lineage
you are building on before proposing a change to it.

---

# The workspace

Your working directory holds everything relevant to this task.

**Read only inside it.** Paths outside this directory — parent directories, or anywhere else on the
machine — are not part of this task. Do not read them, and do not reach them with absolute paths,
`..`, or by changing directory.

`corpus/` provides read-only access to the source corpus used to build this run's initial
representation. You may read and analyze its contents. Access through this symlink is permitted under
the workspace access rules.

**And not over the network either.** No connections to a served model or any other service while you
work.

`corpus_examples/<build>/build_manifest.json` describes the build this run starts from.

```text
SKILL.md                     this file — the contract, and the same for every substrate
feedback.md                  what happened before this iteration
benchmarks/questions.json    the questions your candidate will be asked
corpus_examples/<id>/        what the current build checked
corpus/                      read-only source corpus for this run
candidates/                  every candidate written so far in this run, with its results
harness/                     the agent and its loop
representations/<name>/      one directory per substrate this run starts from, each holding its
                             own REFERENCE.md and the code that implements it
tools/                       what the agent can call
ingest/                      how documents and video are read, chunked, embedded, stored
corpus.py                    the source-side types
```

Read whatever is useful. `representations/<substrate>/REFERENCE.md` is the inventory of what you can
change and what that substrate already provides — read the one for the lineage you are building on
before going looking.

**The code here is a read-only snapshot.** Not a rule — a fact about how this works. Your candidate is
loaded alongside the real installed package, so the only file of yours that runs is the one you write.
If you edit `tools/` or `harness/` here, the edit will appear to succeed and will change nothing, and
your candidate will behave as though you had not made it. To change a tool or the representation,
subclass it inside your candidate file.

This is not a git repository, so git commands will not work here.

Past candidates keep their own directories, so you can read any earlier candidate's source and its
per-question results.

---

# Research skills

Besides its code, a candidate may carry **research skills**, which the agent can pull into its context
part-way through a question when it judges one relevant.

A research skill is a named, reusable procedure for reasoning about evidence: what to establish, in
what order, and how to verify it. Its steps may use abstract research operations such as searching,
filtering, comparing, aggregating or checking evidence, but they do not depend on a particular tool,
schema field, file layout, command form, representation-specific artifact or prompt-specific
mechanism.

Apply this test to each step: if the harness or the representation beneath it were replaced by
another one supporting the same research operations, would the step still be useful and executable in
essentially the same form? If not, that detail belongs in the candidate's code or its prompt, not in
the skill.

A skill is self-contained in the assumptions needed to follow it. If it only works because another
part of the prompt supplies a particular execution constraint or workaround, that detail is part of
the implementation, and it is not written into the skill.

This is how a skill is written whenever you add one or rewrite one.

Declare them as a class attribute. Each has a one-line description, which is all the agent sees until
it activates the skill, and a body, which is the procedure itself:

```python
skills = {
    "<name>": {
        "description": "one line saying what this skill is for",
        "body":        "the procedure the agent follows once it activates this skill",
    },
}
```

**You inherit your parent's skills automatically.** Every skill your parent had is already yours
before you write anything, so declare only what you intend to change:

- a name your parent did not have — **added**
- a name your parent had, declared again — **rewritten**
- a name in `skills_dropped` — **removed**

```python
skills_dropped = ("a_skill_you_want_gone",)
```

A skill you say nothing about is kept exactly as it was. **If changing the repertoire is not part of
your theme, leave it alone** — say nothing about skills at all, and everything your parent had comes
through unchanged. Copying your parent's skills into your own file is unnecessary and makes it harder
to see what you actually changed.

The same name in both `skills` and `skills_dropped` is rejected, because there is no reading of it
that is not a contradiction.

**`candidate.py` is not the whole record of what your candidate has.** The skills it ends up
with are written to `effective_skills.json` in its own directory, and that file is what the agent is
built from. Reading it is how you see the repertoire you are working with, including for earlier
candidates.

Everything else is handled for you. If the candidate's effective skill repertoire contains at least
one skill, the agent is told that skills exist, shown the catalog, and given the means to activate
them. You do not write any of that plumbing and should not describe the mechanism in your own prompt.

Activating a skill costs the agent one turn out of its budget.

# One theme per iteration

A theme is one coherent idea about how to do the research better. **One theme does not mean one file,
one component, or one code edit.** An idea may require coordinated changes across multiple parts of
the system when those changes jointly make that idea work.

For example, changing how the corpus is represented may also require a corresponding tool or
interaction mechanism so that the agent can actually use the new representation. Those changes can
belong to one theme because they implement one research idea together. What should not be bundled
into one theme are independent improvements that could be evaluated separately.

**The test is whether the changes jointly implement one coherent research hypothesis, rather than
several unrelated improvements grouped into one candidate.**

The change is relative to **your parent**, which `feedback.md` names. Start from that candidate's
file rather than from nothing, and read your own change against it before you finish:

```bash
diff -u candidates/<parent>/candidate.py candidates/iter_NNN/candidate.py
```

**Your parent fixes what you inherit. It does not limit what you may read.** The candidate you name
decides your starting state, the build and the skills you inherit, the lineage that is recorded, and
what your result is compared against. Everything else in the workspace is yours to inspect: any other
candidate, and any substrate this run started from, whatever lineage it belongs to.

So you may read and borrow from any candidate, including ones from a different substrate than your
parent's. Borrowing does not change what you inherit or what is recorded as your parent — that stays
the candidate you named. What you borrow does become part of your change, though: it shows up in that
diff. Borrowing another candidate's work and adding something else is appropriate only when both are
necessary parts of the same coherent theme. If they are independent ideas, use as your parent a
candidate that already contains one of them, or test them in separate iterations.

A new tool, together with the instructions the agent needs to use it, can be one theme — neither half
does anything useful on its own. A new representation together with the tool or agent logic required
to use it can likewise be one theme. That same tool together with an unrelated change to how answers
are phrased is two independent ideas, and belongs in separate iterations.

The reason is attribution. If a candidate changes three unrelated things and the score moves, nothing
has been learned about which of them moved it, or whether two cancelled out. Coordinated changes that
jointly realize one hypothesis are attributable to that hypothesis; unrelated changes are not.

To combine independent ideas, test them separately first. Combine them only in a later mutation whose
parent already contains one of them, so the effect of the added idea remains attributable.

---

# What a candidate may and may not contain

**Building a structure over the corpus is the job, not a violation.** Reading every game at build
time and writing something derived from it is what a representation is. The rules below are about
where knowledge lives, not about whether you may have any.

- **What you lay out may hold anything your candidate derived. Your code may not name it.** A tree
  written from what your code found in the corpus is fine, however specific its contents. A value you
  found by looking, written into the file as a literal, is not — it stops being true the moment the
  corpus changes, and nothing will tell you when it does.

- **No storing answers, in any form.** You can read `val.json` to understand why a question failed —
  that is what it is for. What you may not do is carry an answer into your code: no mapping from a
  question, its id, or any part of its text to a result, however it is spelled or encoded. Every
  answer must be found in the corpus at the time the question is asked.

- **Derive a vocabulary, do not transcribe one.** If your idea needs the set of values the corpus
  uses somewhere, have your code find them in the material it is given. A set you assembled by
  reading and typed in is the same mistake as a name written into the file, and a harder one to
  notice.

**Everything your candidate knows about this corpus, it must find for itself — while laying the
corpus out, or while answering a question.** The one thing you may write down is the form the source
arrives in, because nothing can be read without it.

---

# What you expect to happen

`expected` in `proposal.json` should be specific enough to turn out false.

Say what you changed and what you think it will do. "Answers should improve" cannot be wrong.
"Questions needing two sources should improve, questions needing one should be unchanged" can.

Being wrong is a useful iteration. Being unfalsifiable is not.
