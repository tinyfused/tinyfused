// SPDX-License-Identifier: MIT
// Source-level specifier rewrite for hosts whose aliases cannot see the importer (Turbopack's resolveAlias is
// unconditional, so aliasing U -> T there would make T import itself; Bun's runtime onResolve does not see bare
// specifiers). Rewrites only module specifiers that are exactly a selected upstream package, in static
// `from '…'`, side-effect `import '…'`, `import('…')` and `require('…')` (comments allowed between the tokens, e.g.
// webpack magic comments). Strings, comments, template literals and regex literals are data and are never touched.
// The caller must not run it on files inside @tinyfused/* (see next_loader.cjs).
//
// A small JavaScript / TypeScript / JSX scanner, not a parser: it tracks just enough (string, template with nested
// `${…}`, comment, regex-vs-division) to know which string literals are code-level tokens. Quoted strings and regexes
// end at an unescaped line break, so an apostrophe in JSX text hides at most the rest of its own line. Known limits,
// all fail-closed (a hidden import stays stock, it is never mis-rewritten): `/*` in JSX text (`<p>a/*.js</p>`) opens
// a block comment up to the next `*/`, and a `/` the regex-vs-division rule misreads hides the rest of its line.

const IDENT = /[\p{ID_Continue}$‌‍]/u;
// After these keywords a `/` starts a regex literal; after any other identifier it is a division.
const BEFORE_REGEX = new Set(['return', 'typeof', 'instanceof', 'in', 'of', 'new', 'delete', 'void', 'throw', 'case', 'do', 'else', 'yield', 'await']);
// The `)` closing the head of these statements is followed by a statement, so a `/` after it starts a regex.
const STATEMENT_HEAD = new Set(['if', 'while', 'for', 'with']);

/** The end (exclusive) of a quoted string opened at `i`; stops at an unescaped line break. */
function stringEnd(src, i) {
  const q = src[i];
  for (let j = i + 1; j < src.length; j++) {
    const c = src[j];
    if (c === '\\') j += src[j + 1] === '\r' && src[j + 2] === '\n' ? 2 : 1;   // `\<CR><LF>` continues the line
    else if (c === q) return j + 1;
    else if (c === '\n' || c === '\r') return j;
  }
  return src.length;
}

/** The end of a regex literal opened at `i` (character classes may hold `/`); stops at a line break. */
function regexEnd(src, i) {
  let inClass = false;
  for (let j = i + 1; j < src.length; j++) {
    const c = src[j];
    if (c === '\\') j++;
    else if (c === '\n' || c === '\r') return j;
    else if (c === '[') inClass = true;
    else if (c === ']') inClass = false;
    else if (c === '/' && !inClass) {
      let k = j + 1;
      while (k < src.length && IDENT.test(src[k])) k++;    // flags
      return k;
    }
  }
  return src.length;
}

/** Scan template text from `i` (just after '`' or a closing '}'): the end and whether it stopped at `${`. */
function templateChunk(src, i) {
  for (let j = i; j < src.length; j++) {
    const c = src[j];
    if (c === '\\') j++;
    else if (c === '`') return { end: j + 1, expr: false };
    else if (c === '$' && src[j + 1] === '{') return { end: j + 2, expr: true };
  }
  return { end: src.length, expr: false };
}

/** The end of the comment starting at `i`, or -1 when none starts there. */
function commentEnd(src, i) {
  if (src[i] !== '/') return -1;
  if (src[i + 1] === '/') { const n = src.indexOf('\n', i); return n < 0 ? src.length : n; }
  if (src[i + 1] === '*') { const n = src.indexOf('*/', i + 2); return n < 0 ? src.length : n + 2; }
  return -1;
}

/** Whether a `/` after token `prev` (and `prev2` before it) starts a regex literal (else it is a division). */
function regexAllowed(prev, prev2) {
  if (!prev) return true;
  if (prev.type === 'word') return BEFORE_REGEX.has(prev.value);
  if (prev.type !== 'punct') return false;                   // after a string, number, template or regex
  if (prev.value === ')') return prev.head === true;         // `if (x) /re/` vs `f(x) / 2`
  if (prev.value === ']') return false;
  // `i++ / 2`, `n-- / 2`: an adjacent `++` / `--` before `/` is postfix (a prefix one cannot apply to a regex)
  if ((prev.value === '+' || prev.value === '-') && prev2 && prev2.value === prev.value && prev2.end === prev.start) return false;
  return true;
}

/**
 * Every code-level token of `src`, in order: { type: 'word' | 'punct' | 'string' | 'other', value, start, end }.
 * Comments and whitespace are skipped; templates and regexes become one 'other' token (their nested `${…}` code is
 * tokenized too).
 */
function tokenize(src) {
  const tokens = [], braces = [];                            // braces: 'code' for `{`, 'template' for `${`
  const parens = [];                                         // per open `(`: whether it opens an if/while/for/with head
  const push = (type, start, end) => { tokens.push({ type, value: src.slice(start, end), start, end }); return end; };
  const template = (from) => { const t = templateChunk(src, from); if (t.expr) braces.push('template'); return t.end; };
  let i = 0;
  while (i < src.length) {
    const c = src[i];
    if (/\s/.test(c)) { i++; continue; }
    const ce = commentEnd(src, i);
    if (ce >= 0) { i = ce; continue; }
    if (c === '"' || c === "'") i = push('string', i, stringEnd(src, i));
    else if (c === '`') i = push('other', i, template(i + 1));
    else if (c === '/' && regexAllowed(tokens.at(-1), tokens.at(-2))) i = push('other', i, regexEnd(src, i));
    else if (c === '(') { const p = tokens.at(-1); parens.push(isWord(p, ...STATEMENT_HEAD) && notMember(tokens.at(-2))); i = push('punct', i, i + 1); }
    else if (c === ')') { i = push('punct', i, i + 1); tokens.at(-1).head = parens.pop() === true; }
    else if (c === '{') { braces.push('code'); i = push('punct', i, i + 1); }
    else if (c === '}' && braces.at(-1) === 'template') { braces.pop(); i = push('other', i, template(i + 1)); }
    else if (c === '}') { braces.pop(); i = push('punct', i, i + 1); }
    else if (IDENT.test(c)) { let j = i + 1; while (j < src.length && IDENT.test(src[j])) j++; i = push('word', i, j); }
    else i = push('punct', i, i + 1);
  }
  return tokens;
}

const isWord = (t, ...words) => t !== undefined && t.type === 'word' && words.includes(t.value);
const isPunct = (t, ...ps) => t !== undefined && t.type === 'punct' && ps.includes(t.value);
const notMember = (t) => !isPunct(t, '.');                   // x.from('…'), a?.require('…') are calls, not imports

/** Whether the string token at `k` is a module specifier: `from 'x'`, `import 'x'`, `import('x')`, `require('x')`. */
function isSpecifier(tokens, k) {
  const [p1, p2, p3, next] = [tokens[k - 1], tokens[k - 2], tokens[k - 3], tokens[k + 1]];
  if (isWord(p1, 'from', 'import')) return notMember(p2);
  return isPunct(p1, '(') && isWord(p2, 'import', 'require') && notMember(p3) && isPunct(next, ')', ',');
}

/** Rewrite `source`'s imports of each key of `targets` to its value. Returns the source unchanged when none match. */
export function rewriteSpecifiers(source, targets) {
  const keys = Object.keys(targets);
  if (!keys.length || !keys.some((k) => source.includes(k))) return source;
  const tokens = tokenize(source);
  let out = '', last = 0;
  tokens.forEach((t, k) => {
    if (t.type !== 'string') return;
    const spec = t.value.slice(1, -1);
    if (!Object.hasOwn(targets, spec) || t.value.at(-1) !== t.value[0] || !isSpecifier(tokens, k)) return;
    out += source.slice(last, t.start + 1) + targets[spec];
    last = t.end - 1;
  });
  return last === 0 ? source : out + source.slice(last);
}
