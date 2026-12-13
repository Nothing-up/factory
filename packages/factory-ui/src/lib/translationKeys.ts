// What on a page is translated, and the key it is looked up by (10 December). Pure: no DOM, no React, so the page's
// translator (lib/siteLanguage.ts) and the build's extractor (scripts/i18n-extract.ts) read one rule and make one key.
// A shipped translation is found only if the extractor wrote the key exactly as the page asks for it.

/** Never translated, nor anything inside it: code, form fields, drawings, the chat transcript (what was said stays
 *  what was said), the language picker (each language in its own) and anything marked translate="no". */
export const SKIP =
  'script,style,noscript,code,pre,kbd,samp,textarea,input,svg,canvas,iframe,[contenteditable="true"],' +
  '[translate="no"],[data-no-translate],.consoletranscript,.consolechat';
/** The same for attributes: an input's own placeholder is wanted, so only what it sits inside can rule it out. */
export const NO_ATTRS = 'script,style,code,pre,svg,[translate="no"],[data-no-translate],.consoletranscript,.consolechat';
export const ATTRS = ['placeholder', 'title', 'aria-label', 'alt'] as const;
/** The Book's own prose where a page sets it (the Training's chapters): the shipped translations leave it in English,
 *  as they leave the Book itself, so the extractor skips it. The page's translator does not: PLaMo, if the reader
 *  asks, may still translate it. */
export const BOOK_TEXT = '[data-book-text]';

/** The rule in thorp/translate.py (`worth_translating`), kept in step with it by hand: prose and labels, not identifiers. */
export function worthTranslating(s: string): boolean {
  const t = s.trim();
  if (!t || t.length > 1200 || !/\p{L}{2,}/u.test(t)) return false;
  if (!t.includes(' ')) return /^\p{L}{2,}[.:!?…]?$/u.test(t);
  let letters = 0;
  for (const c of t) if (/\p{L}/u.test(c)) letters++;
  return letters >= 0.4 * t.length;
}

export const norm = (s: string): string => s.trim().replace(/\s+/g, ' ');

/** A string with its numbers swapped for {0}, {1} ... : "updated 12:20:12" and "updated 12:20:13" are one sentence, asked
 *  for once; the numbers go back in when the translation is written to the page. A number glued to a letter (9m, pg2600)
 *  is a name, not a number, and stays where it is. */
const NUM = /(?<![\p{L}\d_])\d+(?:[.,:/\-]\d+)*(?![\p{L}\d_])/gu;
export function templatise(s: string): [string, string[]] {
  const nums: string[] = [];
  const t = s.replace(NUM, (m) => `{${nums.push(m) - 1}}`);
  return [t, nums];
}

/** The key a page's string is looked up by, or null when it is not translated at all. */
export function translationKey(raw: string): string | null {
  const [k] = templatise(norm(raw));
  return worthTranslating(k) ? k : null;
}
