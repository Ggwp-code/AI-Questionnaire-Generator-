import { configure } from '@testing-library/react';

// A loaded machine can take longer than the 1 s default to settle an async update.
configure({ asyncUtilTimeout: 3000 });
