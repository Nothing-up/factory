// The tidying and faithfulness check the browser translator uses (17 November: the backend's copies went with Tiny Aya
// Earth, so this file is the one home of the standard a kept translation is held to). PLaMo's own PFML3 prompt is built
// in lib/browserTranslator.ts.

export interface TargetLanguage { code: string; name: string; native_name: string }

const PLACEHOLDER = /\{\d+\}/g;
export const placeholders = (s: string): string[] => (s.match(PLACEHOLDER) || []).sort();

export function tidy(source: string, out: string): string | null {
  let got = (out || '').replace(/<think>[\s\S]*?<\/think>/g, '').trim();
  if (!source.includes('**')) got = got.replace(/\*\*/g, '');
  for (const mark of ['<|END_OF_TURN_TOKEN|>', '<|CHATBOT_TOKEN|>', '<|END_RESPONSE|>', '<|START_RESPONSE|>', '<start_of_turn>', '<end_of_turn>', '<|plamo:tag|>', '<|plamo:bos|>', '<|plamo:msg|>']) got = got.split(mark).join('');
  got = got.trim();
  // the engine now replaces a byte cut mid character (byte-fallback scripts, most often at the end of a
  // translation) with U+FFFD rather than crashing; the marker is not part of the translation and comes off the edges
  got = got.replace(/^\uFFFD+|\uFFFD+$/gu, '').trim();
  if (got.length >= 2 && '"“«'.includes(got[0]) && '"”»'.includes(got[got.length - 1]) && !'"“«'.includes(source[0] || '')) got = got.slice(1, -1).trim();
  if (!got || got.length > 6 * source.length + 60) return null;
  const letters = /[\p{L}]/u;
  if (letters.test(source.replace(PLACEHOLDER, '')) && !letters.test(got.replace(PLACEHOLDER, ''))) return null;
  return got;
}

export function faithful(source: string, out: string, glossary: string[]): boolean {
  return glossary.filter((g) => source.includes(g)).every((n) => out.includes(n)) && placeholders(out).join() === placeholders(source).join();
}

export const budget = (source: string): number => Math.max(48, Math.min(768, source.length + 32));
