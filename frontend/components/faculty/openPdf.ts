// A plain link cannot send X-Dev-User, so the PDF is fetched as a Blob and opened from an object URL.
// The tab is opened first, inside the click, because browsers block window.open after an await.
export async function openPdf(get: () => Promise<Blob>, page = 1): Promise<void> {
  const tab = window.open('', '_blank');
  if (!tab) throw new Error('The browser blocked the new tab. Allow pop-ups for this site and try again.');
  try {
    const url = URL.createObjectURL(await get());
    tab.location.href = `${url}#page=${page}`;
    // Revoke late: the new tab may still be loading the URL.
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
  } catch (err) {
    tab.close();
    throw err;
  }
}
