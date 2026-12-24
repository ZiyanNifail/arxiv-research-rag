// What PaperPilot shows under a source title.
export const details = (source, { date }) => [
  source.authors,
  source.published && `submitted ${date(source.published)}`,
  source.category,
];
