"""Persist scan outcomes separately from the camera inputs. Never receive a scramble."""
import json
import math
import time


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def save_trial(out, data):
    if len(data) > 2048:
        raise ValueError
    raw = json.loads(data)
    if not isinstance(raw, dict):
        raise ValueError
    scenario = raw.get('scenario')
    if scenario not in ('normal','fast','tilt','cover','lighting'):
        raise ValueError
    scan = json.loads(out.with_suffix('.scan.json').read_text())
    solution = scan.get('solution')
    matches, replay = raw.get('matches'), raw.get('replay')
    blind = raw.get('blind')
    if not isinstance(blind, bool):
        raise ValueError
    if blind and solution:
        if type(matches) is not int or not 0 <= matches <= 54 or not isinstance(replay, bool):
            raise ValueError
        result = 'correct' if matches == 54 and replay else 'wrong'
    else:
        matches = replay = None
        result = 'unverified' if solution else 'incomplete'
    def seconds(key):
        v = raw.get(key)
        if type(v) not in (int,float) or not math.isfinite(v) or not 0 <= v <= 86400:
            raise ValueError
        return round(v, 3)
    trial = dict(name=out.name, at=time.strftime('%Y-%m-%d %H:%M:%S'), scenario=scenario,
                 engine=scan['engine'], source=(solution or {}).get('source',scan['engine']),
                 blind=blind, result=result, matches=matches, replay=replay, frames=scan['frames'],
                 known=54-scan['board'].count('?'), missing=scan.get('missing',[]),
                 prompts=scan.get('prompts',0), spatial=scan.get('spatial'),
                 recording=seconds('recording'), first=seconds('first') if solution else None,
                 elapsed=seconds('elapsed'), reason=None)
    if not solution:
        trial['reason'] = ('model_error' if (scan.get('spatial') or {}).get('errors') else
                           'no_detection' if trial['known']==0 else 'missing_faces' if trial['missing']
                           else 'uncertain_colors' if trial['known']<54 else 'ambiguous')
    elif result=='wrong':
        trial['reason'] = 'mismatch' if matches!=54 else 'replay_failed'
    path = out.with_suffix('.trial.json')
    if path.exists():
        return json.loads(path.read_text())
    write_json(path, trial)
    return trial


def last_passed_state(folder):
    """Offer only the latest recording, and only if it passed a reference check."""
    import re
    videos = (p for p in folder.iterdir() if re.fullmatch(
        r'\d{8}-\d{6}-[0-9a-f]{10}-\d{2}-(?:spin|hold)\.(?:webm|mp4)', p.name))
    latest = max(videos, default=None)
    if latest is None:
        return None
    try:
        trial = json.loads(latest.with_suffix('.trial.json').read_text())
        if not (trial.get('name') == latest.name and trial.get('blind') is True
                and trial.get('result') == 'correct' and trial.get('matches') == 54
                and trial.get('replay') is True):
            return None
        solution = json.loads(latest.with_suffix('.scan.json').read_text())['solution']
        state = solution['state']
        if re.fullmatch('[URFDLB]{54}', state) and state[4::9]=='URFDLB':
            return state
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return None
