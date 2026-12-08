import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../../services/tribunalApi', async (orig) => ({
  ...(await orig<typeof import('../../services/tribunalApi')>()),
  options: vi.fn(),
  createTemplate: vi.fn(),
}));
import { ApiError, createTemplate, options } from '../../services/tribunalApi';
import TemplateForm from './TemplateForm';

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(options).mockResolvedValue({
    question_types: [{ key: 'qt_x', label: 'Type X' }, { key: 'qt_y', label: 'Type Y' }],
    bloom_levels: [{ key: 'b_one', label: 'Bloom One' }],
    difficulty_levels: [{ key: 'd_one', label: 'Diff One' }],
    default_ocr_languages: [],
  });
});
afterEach(cleanup);

async function fill(count: string, marks: string) {
  await screen.findByRole('option', { name: 'Type X' });
  await userEvent.type(screen.getByLabelText('Template name'), 'Mid');
  await userEvent.type(screen.getByLabelText('Section title'), 'Part A');
  await userEvent.clear(screen.getByLabelText('Count'));
  await userEvent.type(screen.getByLabelText('Count'), count);
  await userEvent.clear(screen.getByLabelText('Marks each'));
  await userEvent.type(screen.getByLabelText('Marks each'), marks);
}

describe('TemplateForm', () => {
  it('fills selects from options and sends the computed total', async () => {
    vi.mocked(createTemplate).mockResolvedValue({ id: 't1', name: 'Mid', version: 1, spec: { sections: [], total_marks: 0 } });
    const onCreated = vi.fn();
    render(<TemplateForm onCreated={onCreated} />);
    await fill('3', '4');
    expect(screen.getByText('Total marks: 12')).toBeTruthy();
    await userEvent.click(screen.getByRole('button', { name: 'Add section' }));
    expect(screen.getAllByLabelText('Section title')).toHaveLength(2);
    await userEvent.clear(screen.getAllByLabelText('Count')[1]);
    await userEvent.type(screen.getAllByLabelText('Count')[1], '5');
    await userEvent.clear(screen.getAllByLabelText('Marks each')[1]);
    await userEvent.type(screen.getAllByLabelText('Marks each')[1], '2');
    await userEvent.type(screen.getAllByLabelText('Answer any')[1], '2');
    expect(screen.getByText('Total marks: 16')).toBeTruthy();
    await userEvent.type(screen.getAllByLabelText('Section title')[1], 'Part B');
    await userEvent.click(screen.getByRole('button', { name: 'Save template' }));
    const [name, spec] = vi.mocked(createTemplate).mock.calls[0];
    expect(name).toBe('Mid');
    expect(spec.total_marks).toBe(16);
    expect(spec.sections[0]).toMatchObject({
      title: 'Part A', question_type: 'qt_x', bloom: 'b_one', difficulty: 'd_one', count: 3, marks_each: 4,
    });
    expect(spec.sections[0].parts ?? null).toBeNull();
    expect(spec.sections[1]).toMatchObject({ count: 5, marks_each: 2, answer_any: 2 });
    expect(onCreated).toHaveBeenCalled();
  });

  it('sends parts and flags a wrong sum before sending', async () => {
    vi.mocked(createTemplate).mockResolvedValue({ id: 't1', name: 'Mid', version: 1, spec: { sections: [], total_marks: 0 } });
    render(<TemplateForm onCreated={vi.fn()} />);
    await fill('1', '10');
    await userEvent.click(screen.getByLabelText('Split into parts'));
    await userEvent.type(screen.getByLabelText('Part marks'), '4, 5');
    expect(screen.getByText('Part marks add up to 9 but marks each is 10.')).toBeTruthy();
    await userEvent.click(screen.getByRole('button', { name: 'Save template' }));
    expect(createTemplate).not.toHaveBeenCalled();
    await userEvent.clear(screen.getByLabelText('Part marks'));
    await userEvent.type(screen.getByLabelText('Part marks'), '4, 6');
    await userEvent.click(screen.getByRole('button', { name: 'Save template' }));
    expect(vi.mocked(createTemplate).mock.calls[0][1].sections[0].parts).toEqual([4, 6]);
  });

  it('shows server details on failure', async () => {
    vi.mocked(createTemplate).mockRejectedValue(new ApiError(422, 'bad', 'Invalid template', ['section Part A: bad']));
    render(<TemplateForm onCreated={vi.fn()} />);
    await fill('1', '2');
    await userEvent.click(screen.getByRole('button', { name: 'Save template' }));
    expect(await screen.findByText('Invalid template')).toBeTruthy();
    expect(screen.getByText('section Part A: bad')).toBeTruthy();
  });

  it('names the missing field instead of returning silently', async () => {
    render(<TemplateForm onCreated={vi.fn()} />);
    await screen.findByRole('option', { name: 'Type X' });
    await userEvent.click(screen.getByRole('button', { name: 'Save template' }));
    expect((await screen.findByRole('alert')).textContent).toBe('Template name is required.');
    await userEvent.type(screen.getByLabelText('Template name'), 'Mid');
    await userEvent.click(screen.getByRole('button', { name: 'Save template' }));
    expect((await screen.findByRole('alert')).textContent).toBe('Section 1 needs a title.');
    expect(createTemplate).not.toHaveBeenCalled();
  });

  it('disables Save template while the request runs', async () => {
    vi.mocked(createTemplate).mockReturnValue(new Promise(() => {}));
    render(<TemplateForm onCreated={vi.fn()} />);
    await fill('1', '1');
    const save = screen.getByRole('button', { name: 'Save template' }) as HTMLButtonElement;
    await userEvent.click(save);
    expect(save.disabled).toBe(true);
    expect(createTemplate).toHaveBeenCalledTimes(1);
  });

  it('sends the duration and one instruction per line', async () => {
    vi.mocked(createTemplate).mockResolvedValue({ id: 't1', name: 'Mid', version: 1, spec: { sections: [], total_marks: 0 } });
    render(<TemplateForm onCreated={vi.fn()} />);
    await fill('1', '2');
    await userEvent.type(screen.getByLabelText('Duration (minutes)'), '90');
    await userEvent.type(screen.getByLabelText('Instructions (one per line)'), 'Answer all questions.{enter}{enter}  Use a pen.  ');
    await userEvent.click(screen.getByRole('button', { name: 'Save template' }));
    const spec = vi.mocked(createTemplate).mock.calls[0][1];
    expect(spec.duration_minutes).toBe(90);
    expect(spec.instructions).toEqual(['Answer all questions.', 'Use a pen.']);
  });

  it('leaves out an empty duration and instructions', async () => {
    vi.mocked(createTemplate).mockResolvedValue({ id: 't1', name: 'Mid', version: 1, spec: { sections: [], total_marks: 0 } });
    render(<TemplateForm onCreated={vi.fn()} />);
    await fill('1', '2');
    await userEvent.click(screen.getByRole('button', { name: 'Save template' }));
    const spec = vi.mocked(createTemplate).mock.calls[0][1];
    expect('duration_minutes' in spec).toBe(false);
    expect('instructions' in spec).toBe(false);
  });
});
