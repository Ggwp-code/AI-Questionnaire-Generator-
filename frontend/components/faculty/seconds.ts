// One decimal place, without a trailing ".0" for whole numbers.
export const seconds = (n: number): string => String(Math.round(n * 10) / 10);
