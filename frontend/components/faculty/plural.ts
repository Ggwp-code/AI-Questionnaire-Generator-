/** "1 document", "3 documents". */
export const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`;
