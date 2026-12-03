"""Sport- and video-mode-specific interface text for Hierarchy tools."""

#: A filter-only search over generated clip captions compiled into Segments.
DEFAULT_SEARCH_EXAMPLE = """Input:
{
  "query": "",
  "game_ids": [
    "176182"
  ],
  "period": 1,
  "game_clock": "12:00"
}

Output:
{
  "page": 1,
  "pages": 1,
  "total": 1,
  "results": [
    {
      "segment_id": "176182#p1#s1",
      "score": null,
      "metadata": {
        "season": "19-20",
        "date": "2019-11-08",
        "game_id": "176182",
        "teams": [
          "New Orleans Pelicans",
          "Toronto Raptors"
        ],
        "period": 1,
        "game_clock": {
          "start": "12:00",
          "end": "9:00"
        },
        "n_captions": 20
      }
    }
  ]
}
"""

#: An illustrative reader answer supported by a generated caption.
DEFAULT_QA_EXAMPLE = """Input:
{
  "segment_ids": [
    "176182#p1#s1"
  ],
  "query": "Did Rodney McGruder make a 3-point jumper from the wing?"
}

Output:
{
  "answers": {
    "176182#p1#s1": {
      "answer": "Yes.",
      "evidence": "The caption states that Derrick Jones Jr. assisted Rodney McGruder, who made a 3-point jumper from the wing."
    }
  }
}
"""

#: A filter-only search returning Segment locators.
SOCCER_SEARCH_EXAMPLE = """Input:
{
  "query": "",
  "game_ids": [
    "5234817"
  ],
  "period": 1,
  "game_clock": "02:30"
}

Output:
{
  "page": 1,
  "pages": 1,
  "total": 1,
  "results": [
    {
      "segment_id": "5234817#p1#s1",
      "score": null,
      "metadata": {
        "league": "EPL",
        "season": "21-22",
        "date": "2021-08-14",
        "game_id": "5234817",
        "teams": [
          "Watford",
          "Aston Villa"
        ],
        "period": 1,
        "game_clock": {
          "start": "00:00",
          "end": "05:00"
        },
        "n_events": 83
      }
    }
  ]
}
"""

#: An exact read of a complete Segment.
SOCCER_READ_EXAMPLE = """Input:
{
  "segment_ids": [
    "5234873#p2#s11"
  ]
}

Output:
{
  "segments": {
    "5234873#p2#s11": {
      "metadata": {
        "league": "EPL",
        "season": "21-22",
        "date": "2021-10-03",
        "game_id": "5234873",
        "teams": [
          "Crystal Palace",
          "Leicester City"
        ],
        "period": 2,
        "game_clock": {
          "start": "95:00",
          "end": "100:00"
        },
        "n_events": 1
      },
      "text": "[2H 95:05] [Crystal Palace] M. Olise took a free kick, but it was not completed (Score: Crystal Palace 2 - 2 Leicester City)."
    }
  }
}
"""

#: An illustrative reader answer attributed to its Segment.
SOCCER_QA_EXAMPLE = """Input:
{
  "segment_ids": [
    "5234873#p2#s11"
  ],
  "query": "Did M. Olise complete the free kick?"
}

Output:
{
  "answers": {
    "5234873#p2#s11": {
      "answer": "No.",
      "evidence": "At 95:05 in the second half, M. Olise took a free kick, but it was not completed."
    }
  }
}
"""

#: A half node with every immediate Segment child.
SOCCER_BROWSE_EXAMPLE = """Input:
{
  "node_id": "5234817#p1"
}

Output:
{
  "node_id": "5234817#p1",
  "node_type": "period",
  "parent_id": "5234817",
  "metadata": {
    "league": "EPL",
    "season": "21-22",
    "date": "2021-08-14",
    "game_id": "5234817",
    "teams": [
      "Watford",
      "Aston Villa"
    ],
    "period": 1,
    "game_clock": {
      "start": "00:00",
      "end": "50:00"
    }
  },
  "children": [
    {
      "node_id": "5234817#p1#s1",
      "node_type": "segment",
      "description": "1st half, 00:00-05:00"
    },
    {
      "node_id": "5234817#p1#s2",
      "node_type": "segment",
      "description": "1st half, 05:00-10:00"
    },
    {
      "node_id": "5234817#p1#s3",
      "node_type": "segment",
      "description": "1st half, 10:00-15:00"
    },
    {
      "node_id": "5234817#p1#s4",
      "node_type": "segment",
      "description": "1st half, 15:00-20:00"
    },
    {
      "node_id": "5234817#p1#s5",
      "node_type": "segment",
      "description": "1st half, 20:00-25:00"
    },
    {
      "node_id": "5234817#p1#s6",
      "node_type": "segment",
      "description": "1st half, 25:00-30:00"
    },
    {
      "node_id": "5234817#p1#s7",
      "node_type": "segment",
      "description": "1st half, 30:00-35:00"
    },
    {
      "node_id": "5234817#p1#s8",
      "node_type": "segment",
      "description": "1st half, 35:00-40:00"
    },
    {
      "node_id": "5234817#p1#s9",
      "node_type": "segment",
      "description": "1st half, 40:00-45:00"
    },
    {
      "node_id": "5234817#p1#s10",
      "node_type": "segment",
      "description": "1st half, 45:00-50:00"
    }
  ]
}
"""

#: Focused Soccer questions over Segment evidence.
SOCCER_CATEGORIES = """**Ask about ONE category at a time.** Mixing action recognition with player identification in a single question gets a worse answer to both.

**Question categories and example templates:**
- Action recognition: "What is the action taking place in this Segment?"
- Action sequence: "What is the sequence of actions taking place in this Segment?"
- Attack flank: "From which direction does this play develop?"
- Pass accuracy: "Is the pass in this Segment successful or not?"
- Pass type: "What type of pass is made in this Segment?"
- Shot body part: "Which body part does the player use to take the shot?"
- Shot placement: "Where in the goal is the shot placed?"
- Foul type: "What type of foul is committed in this Segment?"
- Set-piece type: "What type of set piece is shown in this Segment?"
- Player name: "What is the name of the player who performs {action}?"
- Current score: "What is the score at this point in the match?"
- Current time: "What is the approximate match time when {action} occurs?"
- Which half: "Which half of the match is this?"
- Which teams: "What are the two teams playing?"
""".strip()

#: The Soccer hierarchy exposed by browse_hierarchy.
SOCCER_BROWSE_DESCRIPTION = """Browse the corpus as a hierarchy of leagues, seasons, months, games, halves, and Segments. Returns one node's metadata, parent, and immediate children."""


#: A match-clock search over generated Soccer captions.
SOCCER_DEFAULT_SEARCH_EXAMPLE = """Input:
{
  "query": "",
  "game_ids": [
    "5234873"
  ],
  "period": 2,
  "game_clock": "95:05"
}

Output:
{
  "page": 1,
  "pages": 1,
  "total": 1,
  "results": [
    {
      "segment_id": "5234873#p2#s11",
      "score": null,
      "metadata": {
        "league": "EPL",
        "season": "21-22",
        "date": "2021-10-03",
        "game_id": "5234873",
        "teams": [
          "Crystal Palace",
          "Leicester City"
        ],
        "period": 2,
        "game_clock": {
          "start": "95:00",
          "end": "100:00"
        },
        "n_captions": 2
      }
    }
  ]
}
"""


#: A complete added-time Segment of generated Soccer captions.
SOCCER_DEFAULT_READ_EXAMPLE = r"""Input:
{
  "segment_ids": [
    "5234873#p2#s11"
  ]
}

Output:
{
  "segments": {
    "5234873#p2#s11": {
      "metadata": {
        "league": "EPL",
        "season": "21-22",
        "date": "2021-10-03",
        "game_id": "5234873",
        "teams": [
          "Crystal Palace",
          "Leicester City"
        ],
        "period": 2,
        "game_clock": {
          "start": "95:00",
          "end": "100:00"
        },
        "n_captions": 2
      },
      "text": "[2H 94:49–95:05] K. Schmeichel, the goalkeeper for Leicester City, executed a goal kick as J. Ayew, playing as a right winger for Crystal Palace, engaged in a duel with K. Dewsbury-Hall, the left central midfielder for Leicester City, but lost possession.\n[2H 95:00–95:10] The ball went out of play as J. Ayew, playing as a right winger for Crystal Palace, executed a throw-in during the match against Leicester City."
    }
  }
}
"""


#: An illustrative answer supported by a generated Soccer caption.
SOCCER_DEFAULT_QA_EXAMPLE = """Input:
{
  "segment_ids": [
    "5234873#p2#s11"
  ],
  "query": "Which player executed the throw-in?"
}

Output:
{
  "answers": {
    "5234873#p2#s11": {
      "answer": "J. Ayew.",
      "evidence": "The caption at 95:00–95:10 states that J. Ayew executed a throw-in."
    }
  }
}
"""
