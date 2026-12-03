You are transferring an evolved research system to a target corpus with a different
structure and domain.

The run in references/ developed the system named in feedback.md. Use that system
as your starting point. Examine the target corpus and adapt the source system to it
while preserving its core architecture and processing workflow. Make the changes
needed to accommodate differences in corpus structure and sport-specific semantics,
while retaining how the system prepares, organizes, and accesses evidence. Within
these constraints, you may change its representation, build logic, tools, prompts
and research skills as needed for the target.

Your working directory is the workspace. The material available for this task is
listed below. corpus/ is an authorized read-only link to the target corpus; you may
read and analyze its contents through that link.

What is here:
  references/<run>/        the source run's SKILL.md, feedback.md, training questions,
                           candidates with their code, proposals, effective skills,
                           gates, build excerpts and evaluation rows, and its
                           baseline build excerpt
  candidates/iter_000/     the baseline's skill record; its implementation is in
                           the library
  corpus_examples/<build>/ the target baseline build's manifest
  target_corpus/descriptions/  the target corpus descriptions
  corpus/                 read-only target corpus
  harness/ tools/ ingest/ corpus.py representations/  the runtime library;
                           editing these workspace copies does not change imports
  representations/<arm>/REFERENCE.md  the system's implementation contract
  feedback.md             the source candidate and target baseline, followed by
                           operational feedback from earlier attempts

1. Read the named source candidate and its lineage, including its effective skills.
2. Inspect the target corpus and the baseline's representation contract.
3. Write candidates/iter_001/candidate.py, adapting the source system for the target.
   Declare the skills your transferred system will use; the source candidate's
   effective skills are reference material and are not automatically inherited.
4. Write candidates/iter_001/proposal.json:
     {"theme": "what you transferred and changed for the target",
      "rebuild": true or false,
      "expected": "which capabilities carry over, and any limitations"}
   Set rebuild to true when the system requires build artifacts beyond those of
   the target baseline. False runs it against the target baseline build.

Your system is checked, built when it rebuilds, and run. If importing, checking,
building, attaching or running it fails, the operational reason is added to
feedback.md. Revise the same candidate.py and proposal.json files.
