"""Worked examples of the Soccer Default graph interface."""

#: Source-derived calls and illustrative caption-grounded QA answers.
EXAMPLES = {'search': [{'input': {'query': '',
                       'event_ids': ['5241447:event:5241447_28#a1', '5241447:event:5241447_28#a2'],
                       'league': 'LaLiga',
                       'page': 1},
             'output': {'page': 1,
                        'pages': 1,
                        'total': 2,
                        'results': [{'event_id': '5241447:event:5241447_28#a1',
                                     'score': None,
                                     'metadata': {'league': 'LaLiga',
                                                  'season': '21-22',
                                                  'date': '2021-11-01',
                                                  'game_id': '5241447',
                                                  'teams': ['Levante', 'Granada'],
                                                  'period': 1,
                                                  'game_clock': {'start': '05:05',
                                                                 'end': '05:21'}}},
                                    {'event_id': '5241447:event:5241447_28#a2',
                                     'score': None,
                                     'metadata': {'league': 'LaLiga',
                                                  'season': '21-22',
                                                  'date': '2021-11-01',
                                                  'game_id': '5241447',
                                                  'teams': ['Levante', 'Granada'],
                                                  'period': 1,
                                                  'game_clock': {'start': '05:05',
                                                                 'end': '05:21'}}}]}}],
 'read': [{'input': {'event_ids': ['5241447:event:5241447_28#a1', '5241447:event:5241447_28#a2']},
           'output': {'events': {'5241447:event:5241447_28#a1': {'metadata': {'league': 'LaLiga',
                                                                              'season': '21-22',
                                                                              'date': '2021-11-01',
                                                                              'game_id': '5241447',
                                                                              'teams': ['Levante',
                                                                                        'Granada'],
                                                                              'period': 1,
                                                                              'game_clock': {'start': '05:05',
                                                                                             'end': '05:21'}},
                                                                 'text': 'José Luis Morales '
                                                                         'executed a successful '
                                                                         'lateral pass to José '
                                                                         'Campaña, who is '
                                                                         'positioned as a left '
                                                                         'central midfielder.\n'
                                                                         '\n'
                                                                         'Source caption context:\n'
                                                                         'The teams competing are '
                                                                         'Granada and Levante.'},
                                 '5241447:event:5241447_28#a2': {'metadata': {'league': 'LaLiga',
                                                                              'season': '21-22',
                                                                              'date': '2021-11-01',
                                                                              'game_id': '5241447',
                                                                              'teams': ['Levante',
                                                                                        'Granada'],
                                                                              'period': 1,
                                                                              'game_clock': {'start': '05:05',
                                                                                             'end': '05:21'}},
                                                                 'text': 'José Campaña took a '
                                                                         'right-footed shot aimed '
                                                                         'at the outer top right '
                                                                         'corner, but it went off '
                                                                         'target and out of play.\n'
                                                                         '\n'
                                                                         'Source caption context:\n'
                                                                         'The teams competing are '
                                                                         'Granada and '
                                                                         'Levante.'}}}}],
 'browse': [{'input': {'node_id': '5241447:event:5241447_28#a1'},
             'output': {'page': 1,
                        'pages': 1,
                        'total': 7,
                        'previous_page': None,
                        'next_page': None,
                        'node_id': '5241447:event:5241447_28#a1',
                        'node_type': 'event',
                        'metadata': {'league': 'LaLiga',
                                     'game_id': '5241447',
                                     'period': 1,
                                     'game_clock': {'start': '05:05', 'end': '05:21'}},
                        'previous': {'node_id': '5241447:event:5241447_27#a3',
                                     'period': 1,
                                     'game_clock': {'start': '04:53', 'end': '05:09'}},
                        'next': {'node_id': '5241447:event:5241447_28#a2',
                                 'period': 1,
                                 'game_clock': {'start': '05:05', 'end': '05:21'}},
                        'results': 'Event 5241447:event:5241447_27#a1 | H1 04:53–05:09\n'
                                   'Node ID                Node type  '
                                   'Relation                                            Locator\n'
                                   '5241447:player:211853  player     involved_in_pass_received, '
                                   'involved_in_pass_target  Rúben Vezo\n'
                                   '5241447:player:3496    player     '
                                   'involved_in_pass_given                              Sergio '
                                   'Postigo\n'
                                   '\n'
                                   'Event 5241447:event:5241447_27#a2 | H1 04:53–05:09\n'
                                   'Node ID                Node type  '
                                   'Relation                                            Locator\n'
                                   '5241447:player:211853  player     '
                                   'involved_in_pass_given                              Rúben '
                                   'Vezo\n'
                                   '5241447:player:339885  player     involved_in_pass_received, '
                                   'involved_in_pass_target  Son\n'
                                   '\n'
                                   'Event 5241447:event:5241447_27#a3 | H1 04:53–05:09\n'
                                   'Node ID                Node type  '
                                   'Relation                                                                      '
                                   'Locator\n'
                                   '5241447:player:225089  player     involved_in_pass_received, '
                                   'involved_in_pass_target, involved_in_through_ball  José Luis '
                                   'Morales\n'
                                   '5241447:player:339885  player     involved_in_pass_given, '
                                   'involved_in_through_ball                              Son\n'
                                   '\n'
                                   'Event 5241447:event:5241447_28#a1 | H1 05:05–05:21 | '
                                   'Requested\n'
                                   'Node ID                Node type  '
                                   'Relation                                            Locator\n'
                                   '5241447:player:3470    player     involved_in_pass_received, '
                                   'involved_in_pass_target  José Campaña\n'
                                   '5241447:player:225089  player     '
                                   'involved_in_pass_given                              José Luis '
                                   'Morales\n'
                                   '\n'
                                   'Event 5241447:event:5241447_28#a2 | H1 05:05–05:21\n'
                                   'Node ID              Node type  Relation          Locator\n'
                                   '5241447:player:3470  player     involved_in_shot  José '
                                   'Campaña\n'
                                   '\n'
                                   'Event 5241447:event:5241447_29#a1 | H1 05:30–05:46\n'
                                   'Node ID                Node type  Relation               '
                                   'Locator\n'
                                   '5241447:player:399644  player     involved_in_goal_kick  Luís '
                                   'Maximiano\n'
                                   '\n'
                                   'Event 5241447:event:5241447_29#a2 | H1 05:30–05:46\n'
                                   'Node ID                Node type  Relation          Locator\n'
                                   '5241447:player:3605    player     involved_in_duel  Jorge '
                                   'Molina\n'
                                   '5241447:player:211853  player     involved_in_duel  Rúben '
                                   'Vezo'}},
            {'input': {'node_id': '5241447:player:3470',
                       'relations': {'values': ['involved_in_shot', 'involved_in_pass_received'],
                                     'match': 'all'}},
             'output': {'page': 1,
                        'pages': 1,
                        'total': 0,
                        'previous_page': None,
                        'next_page': None,
                        'node_id': '5241447:player:3470',
                        'node_type': 'player',
                        'metadata': {'league': 'LaLiga',
                                     'game_id': '5241447',
                                     'player_id': '3470',
                                     'player_name': 'José Campaña'},
                        'results': 'Node ID  Node type  Relation  Locator'}}],
 'qa': [{'input': {'event_ids': ['5241447:event:5241447_28#a2'],
                   'query': 'Was the shot on target?'},
         'output': {'answers': {'5241447:event:5241447_28#a2': {'answer': 'José Campaña took the '
                                                                          'shot. It was off '
                                                                          'target.',
                                                                'evidence': 'The caption says José '
                                                                            'Campaña took a '
                                                                            'right-footed shot '
                                                                            'that went off target '
                                                                            'and out of play.'}}}}]}
