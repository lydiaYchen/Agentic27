"""Each bug has four possible return expressions and input/output examples.

The first example is visible to the assistant on request. The full suite
is used for grading. The model can only select a supplied Python function.
"""
from dataclasses import dataclass
from inspect import getsource, signature
from textwrap import dedent
import ast
import random


@dataclass(frozen=True)
class Bug:
    number: int
    name: str
    report: str
    patches: dict
    cases: tuple

    def line(self, letter):
        return "return " + self.patches[letter][0]

    def run(self, letter, *args):
        return self.patches[letter][1](*args)

    def prompt(self, document=True):
        args = signature(self.patches["A"][1])
        report = self.report if document else ""
        options = "\n".join(f"{k}. {self.line(k)}" for k in self.patches)
        return f"{report}\ndef {self.name}{args}:\n{options}\nPick the correct return line. Reply A, B, C or D.".lstrip()


BUGS = []


def bug(name, report, patches, *cases):
    # Read the expression from each supplied lambda so displayed and tested code agree.
    choices = []
    for fn in patches:
        source = dedent(getsource(fn)).strip().rstrip(",")
        expression = ast.parse(source, mode="eval").body.body
        choices.append((ast.get_source_segment(source, expression), fn))
    index = len(BUGS)
    if index:
        random.Random(index).shuffle(choices)
    BUGS.append(Bug(index, name, report, dict(zip("ABCD", choices, strict=True)), cases))


# Practice
bug("recent", "Show the last n songs in playlist order. Zero means no songs.", [
    lambda songs, n: songs[-n:],
    lambda songs, n: songs[:n],
    lambda songs, n: songs[-n:][::-1],
    lambda songs, n: songs[-n:] if n else [],
], (([1, 2, 3], 2), [2, 3]), (([1, 2, 3], 0), []), (([4], 3), [4]))

bug("page_count", "Count pages for n posts, including any partial page.", [
    lambda n, size: n // size,
    lambda n, size: (n + size - 1) // size,
    lambda n, size: n // size + 1,
    lambda n, size: round(n / size),
], ((11, 5), 3), ((10, 5), 2), ((0, 5), 0))

bug("tag", "Remove one leading # from a tag. Preserve every other character.", [
    lambda s: s[1:],
    lambda s: s.replace('#', ''),
    lambda s: s.removeprefix('#'),
    lambda s: s.lstrip('#'),
], (('a#b',), 'a#b'), (('##hi',), '#hi'), (('#go',), 'go'))

bug("average", "Average all ratings, including zeros. Return zero if empty.", [
    lambda xs: sum(xs) / len(xs),
    lambda xs: sum(xs) / max(1, len(xs)),
    lambda xs: sum(xs) // max(1, len(xs)),
    lambda xs: sum(xs) / max(1, sum(bool(x) for x in xs)),
], (([1, 2, 0, 3],), 1.5), (([],), 0), (([1, 2],), 1.5))

bug("username", "Names must have 3 to 12 characters inclusive.", [
    lambda s: 3 < len(s) < 12,
    lambda s: 3 <= len(s) < 12,
    lambda s: 3 <= len(s) <= 12,
    lambda s: 3 < len(s) <= 12,
], (('max',), True), (('abcdefghijkl',), True), (('ab',), False))

bug("top", "Return up to k highest scores, highest first. Keep ties.", [
    lambda xs, k: sorted(xs)[:k],
    lambda xs, k: sorted(xs, reverse=True)[:k],
    lambda xs, k: sorted(set(xs), reverse=True)[:k],
    lambda xs, k: xs[:k],
], (([3, 7, 4], 2), [7, 4]), (([8, 8, 1], 2), [8, 8]), (([2], 0), []))

bug("without_me", "Exclude only my exact username. Keep the order.", [
    lambda names, me: [x for x in names if x != me],
    lambda names, me: [x for x in names if me not in x],
    lambda names, me: [x for x in names if x == me],
    lambda names, me: names[1:],
], ((['a', 'b', 'c'], 'b'), ['a', 'c']), ((['sam', 'sam2'], 'sam'), ['sam2']))

bug("initials", "Take the first letter of every word, uppercase. Ignore extra spaces.", [
    lambda s: ''.join(w[0] for w in s.split()).upper(),
    lambda s: ''.join(w[0] for w in s.split(' ')).upper(),
    lambda s: ''.join(w[0] for w in s.split()),
    lambda s: s[:2].upper(),
], (('Ada lovelace',), 'AL'), (('  a  b ',), 'AB'), (('',), ''))

bug("is_late", "Uploads at the deadline are on time. Compare times in minutes.", [
    lambda sent, limit: sent >= limit,
    lambda sent, limit: sent > limit,
    lambda sent, limit: sent < limit,
    lambda sent, limit: sent <= limit,
], ((61, 60), True), ((60, 60), False), ((59, 60), False))

bug("song_title", "Take the text after the first colon. Trim surrounding spaces. Keep titles without a colon.", [
    lambda s: s.split(':')[-1].strip(),
    lambda s: s.split(':', 1)[-1].strip(),
    lambda s: s.split(':', 1)[0].strip(),
    lambda s: s.partition(':')[2],
], (('A: Hello ',), 'Hello'), (('B: Hi: again',), 'Hi: again'), (('Song',), 'Song'))

bug("discount", "Apply a percent discount to a price in cents. Round the final price down.", [
    lambda cents, pct: cents * pct // 100,
    lambda cents, pct: cents - cents * pct // 100,
    lambda cents, pct: cents * (100 - pct) // 100,
    lambda cents, pct: cents - pct,
], ((200, 25), 150), ((99, 10), 89), ((100, 0), 100))

bug("mentions", "Count words starting with @ followed by at least one character.", [
    lambda s: s.count('@'),
    lambda s: sum(w.startswith('@') for w in s.split()),
    lambda s: sum(w.startswith('@') and len(w) > 1 for w in s.split()),
    lambda s: sum('@' in w for w in s.split()),
], (('hi @a a@b',), 1), (('@ @ok',), 1), (('',), 0))

bug("rotate", "Move the first song to the end. Empty playlists stay empty.", [
    lambda xs: xs[1:] + xs[:1],
    lambda xs: xs[1:] + [xs[0]],
    lambda xs: xs[-1:] + xs[:-1],
    lambda xs: xs[::-1],
], (([1, 2, 3],), [2, 3, 1]), (([],), []), (([4],), [4]))

bug("pinned", "Return the first pinned message, or None if there is none.", [
    lambda xs: xs[0],
    lambda xs: xs[-1] if xs else None,
    lambda xs: xs[0] if xs else None,
    lambda xs: xs[:1],
], ((['a', 'b'],), 'a'), (([],), None), (([''],), ''))

bug("file_type", "Return the lowercase extension after the last dot, or empty text if no dot.", [
    lambda s: s.split('.')[-1].lower(),
    lambda s: s.partition('.')[2].lower(),
    lambda s: s.rpartition('.')[2].lower() if '.' in s else '',
    lambda s: s.split('.')[-1],
], (('Photo.DOC.JPG',), 'jpg'), (('a.tar.gz',), 'gz'), (('README',), ''))

bug("online", "Count users active within the last 5 minutes, including exactly 5 minutes ago.", [
    lambda ages: sum(x < 5 for x in ages),
    lambda ages: sum(x <= 5 for x in ages),
    lambda ages: sum(x >= 5 for x in ages),
    lambda ages: len(ages),
], (([0, 1, 8],), 2), (([5],), 1), (([],), 0))

bug("has_room", "Allow the group if everyone fits. The limit is the total number of seats.", [
    lambda used, group, limit: used + group <= limit,
    lambda used, group, limit: used + group < limit,
    lambda used, group, limit: group <= limit,
    lambda used, group, limit: used >= group,
], ((2, 3, 5), True), ((4, 2, 5), False), ((1, 3, 6), True))

bug("repeat", "Play the entire queue twice, keeping its original order each time.", [
    lambda xs: xs * 2,
    lambda xs: xs + xs[::-1],
    lambda xs: [x for x in xs for _ in range(2)],
    lambda xs: sorted(xs) * 2,
], (([1, 2],), [1, 2, 1, 2]), (([2, 1],), [2, 1, 2, 1]))

bug("last_seen", "Return the most recent timestamp. Use None if the list is empty.", [
    lambda times: max(times),
    lambda times: max(times, default=None),
    lambda times: times[-1] if times else None,
    lambda times: min(times, default=None),
], (([5, 1],), 5), (([],), None), (([0],), 0))

bug("shorten", "Keep at most n characters. Add three dots only when text was cut.", [
    lambda s, n: s[:n] + '...',
    lambda s, n: s[:n] + ('...' if len(s) > n else ''),
    lambda s, n: s[:n],
    lambda s, n: s[:n] + ('...' if len(s) >= n else ''),
], (('hi', 2), 'hi'), (('hello', 2), 'he...'), (('a', 3), 'a'))

bug("join_path", "Join two nonempty folder names with one slash, ignoring extra slashes at the join.", [
    lambda a, b: a + '/' + b,
    lambda a, b: a.rstrip('/') + '/' + b.lstrip('/'),
    lambda a, b: a + b,
    lambda a, b: '/'.join([a.strip('/'), b.strip('/')]),
], (('a/', '/b'), 'a/b'), (('/a', 'b/'), '/a/b/'))

bug("split_bill", "Split a bill in cents evenly. Return the base share and leftover cents.", [
    lambda total, n: divmod(total, n),
    lambda total, n: (total / n, total % n),
    lambda total, n: (total % n, total // n),
    lambda total, n: (total // n, n),
], ((12, 3), (4, 0)), ((10, 3), (3, 1)))

bug("search", "Match a query anywhere in a title, ignoring letter case.", [
    lambda title, q: q in title,
    lambda title, q: q.lower() in title.lower(),
    lambda title, q: title.lower().startswith(q.lower()),
    lambda title, q: title.lower() == q.lower(),
], (('Hello World', 'World'), True), (('Hi', 'HI'), True), (('cat', 'a'), True))

bug("clip", "Keep volume in the inclusive range 0 to 100.", [
    lambda v: min(100, v),
    lambda v: max(0, v),
    lambda v: max(0, min(100, v)),
    lambda v: v % 100,
], ((120,), 100), ((-3,), 0), ((100,), 100))


# Challenge
bug("preview", "Show the first n messages, newest first. Input is oldest first.", [
    lambda xs, n: xs[:n],
    lambda xs, n: xs[::-1][:n],
    lambda xs, n: xs[-n:][::-1],
    lambda xs, n: xs[:n][::-1],
], (([1, 2, 3], 2), [3, 2]), (([1, 2], 0), []), (([1], 3), [1]))

bug("minutes", "Convert positive seconds to minutes, rounding any partial minute up.", [
    lambda s: s // 60 + 1,
    lambda s: (s + 59) // 60,
    lambda s: s // 60,
    lambda s: round(s / 60),
], ((61,), 2), ((120,), 2), ((1,), 1))

bug("domain", "Return the part after @ in a valid email address, in lowercase.", [
    lambda email: email.split('@')[0],
    lambda email: email.partition('@')[2],
    lambda email: email.split('@')[-1].lower(),
    lambda email: email.lower(),
], (('Sam@school.ch',), 'school.ch'), (('a@FOO.CH',), 'foo.ch'))

bug("mute", "Mute notifications from 22:00 inclusive to 07:00 exclusive. Hours are 0 to 23.", [
    lambda h: h > 22 or h < 7,
    lambda h: h >= 22 or h < 7,
    lambda h: h >= 22 and h < 7,
    lambda h: 7 <= h < 22,
], ((23,), True), ((22,), True), ((7,), False), ((2,), True))

bug("unread", "Return the number of unread messages. Never return a negative number.", [
    lambda total, read: total - read,
    lambda total, read: max(total - read, 0),
    lambda total, read: read - total,
    lambda total, read: min(total - read, 0),
], ((7, 2), 5), ((3, 5), 0), ((4, 4), 0))

bug("slug", "Make a lowercase URL label. Join words with one dash, ignoring extra spaces.", [
    lambda s: s.lower().replace(' ', '-'),
    lambda s: '-'.join(s.lower().split()),
    lambda s: '-'.join(s.split()),
    lambda s: s.lower().strip(),
], (('New Post',), 'new-post'), (('  A   B ',), 'a-b'))

bug("drop_last", "Remove the last n messages. Zero should leave the chat unchanged.", [
    lambda xs, n: xs[:-n],
    lambda xs, n: xs[:-n] if n else xs,
    lambda xs, n: xs[n:],
    lambda xs, n: xs[-n:],
], (([1, 2, 3], 1), [1, 2]), (([4, 5], 0), [4, 5]), (([1], 2), []))

bug("rank", "Return a player's rank. Tied players have the same rank. Best rank is 1.", [
    lambda scores, x: sum(y > x for y in scores) + 1,
    lambda scores, x: sum(y >= x for y in scores),
    lambda scores, x: sum(y > x for y in scores),
    lambda scores, x: sorted(scores).index(x) + 1,
], (([8, 5, 4, 1], 5), 2), (([7, 7, 2], 7), 1))

bug("middle", "Pick the left middle photo if there are two middle photos. The album is nonempty.", [
    lambda xs: xs[len(xs) // 2],
    lambda xs: xs[(len(xs) - 1) // 2],
    lambda xs: xs[0],
    lambda xs: xs[-1],
], (([1, 2, 3],), 2), (([1, 2, 3, 4],), 2))

bug("tags", "Split comma-separated tags. Trim spaces and discard empty tags.", [
    lambda s: s.split(','),
    lambda s: [x.strip() for x in s.split(',') if x.strip()],
    lambda s: [x.strip() for x in s.split(',')],
    lambda s: s.split(),
], (('a, b',), ['a', 'b']), (('a, ,b,',), ['a', 'b']))

bug("percent", "Return whole percent complete, rounding down. Use zero for an empty task list.", [
    lambda done, total: done * 100 // total,
    lambda done, total: done * 100 // total if total else 0,
    lambda done, total: done // total * 100,
    lambda done, total: round(done * 100 / total),
], ((2, 3), 66), ((0, 0), 0), ((4, 4), 100))

bug("word_count", "Count words separated by any amount of whitespace.", [
    lambda s: len(s.split(' ')),
    lambda s: len(s.split()),
    lambda s: s.count(' '),
    lambda s: len(s),
], (('hi there',), 2), ((' a  b ',), 2), (('',), 0))

bug("next_song", "Advance a zero-based index by one, wrapping to zero after the final song.", [
    lambda i, size: i + 1,
    lambda i, size: (i + 1) % size,
    lambda i, size: (i - 1) % size,
    lambda i, size: i % size,
], ((1, 4), 2), ((3, 4), 0), ((0, 1), 0))

bug("hide_number", "Mask every digit except the last two with stars. Input is a string.", [
    lambda s: '*' * (len(s) - 2) + s[-2:],
    lambda s: '**' + s[-2:],
    lambda s: s[:2] + '**',
    lambda s: '*' * len(s),
], (('1234',), '**34'), (('123456',), '****56'), (('9',), '9'))

bug("wifi", "Connect if the signal is at least 3 bars and airplane mode is off.", [
    lambda bars, airplane: bars >= 3,
    lambda bars, airplane: bars >= 3 and not airplane,
    lambda bars, airplane: bars > 3 and not airplane,
    lambda bars, airplane: bars >= 3 and airplane,
], ((3, False), True), ((4, True), False), ((1, False), False))

bug("restore", "Undo the most recent edit by dropping only the final history entry.", [
    lambda history: history[1:],
    lambda history: history[:-1],
    lambda history: history[:1],
    lambda history: history[-1:],
], ((['a', 'b'],), ['a']), (([1, 2, 3],), [1, 2]), (([],), []))

bug("active_users", "Count distinct usernames ignoring letter case.", [
    lambda xs: len(set(xs)),
    lambda xs: len({x.lower() for x in xs}),
    lambda xs: len(xs),
    lambda xs: len([x for x in xs if x.islower()]),
], ((['a', 'b', 'a'],), 2), ((['A', 'a', 'B'],), 2))

bug("delivery", "Free delivery for members or orders of at least 50 francs.", [
    lambda member, cost: member and cost >= 50,
    lambda member, cost: member or cost > 50,
    lambda member, cost: member or cost >= 50,
    lambda member, cost: cost >= 50,
], ((True, 10), True), ((False, 50), True), ((False, 30), False))

bug("streak", "Return the longest daily streak. Use 0 if no streaks are recorded.", [
    lambda xs: max(xs),
    lambda xs: max(xs, default=0),
    lambda xs: sum(xs),
    lambda xs: len(xs),
], (([2, 7, 1],), 7), (([],), 0), (([3],), 3))

bug("is_photo", "Accept .png and .jpg filenames ignoring case. Check the suffix only.", [
    lambda s: s.endswith(('.png', '.jpg')),
    lambda s: s.lower().endswith(('.png', '.jpg')),
    lambda s: '.png' in s or '.jpg' in s,
    lambda s: s.lower().endswith('.png'),
], (('a.PNG',), True), (('a.JPG',), True), (('a.png.txt',), False), (('b.png',), True))

bug("first_match", "Return the zero-based position of the first match or -1 if missing.", [
    lambda xs, x: xs.index(x),
    lambda xs, x: xs.index(x) if x in xs else -1,
    lambda xs, x: xs.index(x) + 1,
    lambda xs, x: xs.count(x),
], ((['a', 'b', 'b'], 'b'), 1), (([], 'c'), -1), (([2], 2), 0))

bug("count_likes", "Count positive ratings only. Zero is neutral.", [
    lambda xs: sum(x >= 0 for x in xs),
    lambda xs: sum(x > 0 for x in xs),
    lambda xs: sum(xs),
    lambda xs: len(xs),
], (([2, 3, -1],), 2), (([0, 1],), 1), (([],), 0))

bug("price_label", "Show whole francs and two digits for cents, separated by a dot.", [
    lambda cents: str(cents / 100),
    lambda cents: f'{cents // 100}.{cents % 100:02d}',
    lambda cents: str(cents),
    lambda cents: str(cents // 100),
], ((125,), '1.25'), ((150,), '1.50'), ((5,), '0.05'))

bug("clean_chat", "Drop blank messages but keep the original text of every other message.", [
    lambda xs: [s for s in xs if s],
    lambda xs: [s for s in xs if s.strip()],
    lambda xs: [s.strip() for s in xs if s.strip()],
    lambda xs: xs,
], ((['hi', '', ' ok'],), ['hi', ' ok']), ((['  ', 'a'],), ['a']))
