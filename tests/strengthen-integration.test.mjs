
 // Kaw Companion — SI-01 through SI-06 offline runtime regression suite.
// Run from the repository root: node tests/strengthen-integration.test.mjs
// Optional argument: path to a trusted tutor.js snapshot.
// Classroom excerpts: anonymous December 2026 pilot, Student 5.
// Scripted inputs and supplied AI observations are test fixtures, not pilot outcomes.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const sourcePath = process.argv[2] ?? fileURLToPath(new URL('../api/tutor.js', import.meta.url));
const original = fs.readFileSync(sourcePath, 'utf8');
const imports = original.match(/^import .*;\r?$/gm) ?? [];
assert.deepEqual(imports.map(line => line.trim()), [
    'import OpenAI from "openai";',
    'import { SAFETY_RESPONSES } from "../lib/safetyResponses.js";',
    'import { classifyMessage } from "../lib/safetyCheck.js";',
], 'Review harness when tutor.js imports change');
assert.match(original, /^export default async function handler\(/m);
const source = original.replace(/^import .*;\r?$/gm, '').replace(/^export default async function handler\(/m, 'async function handler(');
const unexpectedProviderCalls = [];
const context = vm.createContext({
    structuredClone,
    process: { env: {} },
    console: { log() {}, warn() {}, error() {} },
    OpenAI: class {
        constructor() {
            this.chat = { completions: { create: async request => {
             unexpectedProviderCalls.push(request?.response_format?.json_schema?.name ?? 'unknown');
             throw Error('Unexpected provider call in offline test');
            } } };
        }
    },
});
vm.runInContext(source, context, { filename: sourcePath });
const runtime = vm.runInContext(`({
    defaultState, updateStateFromStudent, cleanText, sanitizeObservationReport,
    getActiveGuidedConstructionContext, buildGuidedConstructionAdditionalSupportEndpoint,
    resumeGuidedConstructionAdditionalSupportEndpoint,
    buildGuidedConstructionInstructionalLocation, correctObviousStudentSpelling,
    setProviders(observe, semantic, resume) {
        buildObservationReport = async (state, message) => observe(message);
        getEssentialDetailSemanticEvidence = semantic;
        const originalResumeObserver = getGuidedConstructionEndpointResumeObservation;
        getGuidedConstructionEndpointResumeObservation = async input =>
            buildGuidedConstructionAdditionalSupportEndpoint(input.state)?.endpointStatus === 'established'
             ? resume(input.message) : originalResumeObserver(input);
        interpretRedirectIntent = async () => ({ interpretationStatus: 'noRedirectObserved', source: 'testFixture' });
    }
})`, context);

const MAIN = 'The main idea that peer pressure does cause bullying.';
const TOPIC = 'Peer influence and how it causes bullying.';
const ABOUT = 'Bullying in early adolescance.';
const CONTRIBUTION = 'Jack from Lord of the Flies tries receives pressure and want to belong from the other boys. This makes him try to slander and bully                            Ralph out of leadership.';
const HELP = 'I want the detail to describe how this relates to the main idea.';
const MIXED = CONTRIBUTION + ' ' + HELP;
const REVISION = "Jack is an example of peer pressured bullying through want of fitting in. His exclusion and want for more power led him to slander and make fun of the leader, Ralph, in hopes for the other boys to relate and follow him. This is a prime example of the type of bullying shown, since it's a boy pursuing to fit in by putting another down.";
const STUCK = "I don't know"; // scripted, not a pilot quote
const INVALID = 'because it does'; // scripted insufficient response
const RESUME = 'I checked my notes and I am ready.'; // scripted endpoint acknowledgment
const clean = runtime.cleanText;
const expected = detail => detail.trim().replace(/\s+/g, ' ');
const plain = value => JSON.parse(JSON.stringify(value));

runtime.setProviders(
    message => {
      const m = clean(message);
      const mixed = m === clean(MIXED);
      const stuck = m === STUCK;
      const valid = mixed || m === clean(REVISION);
      return runtime.sanitizeObservationReport({
         observations: mixed ? [{category: 'clarificationRequest', evidenceText: HELP, confidence: 1}]
            : stuck ? [{category: 'uncertaintyExpression', evidenceText: STUCK, confidence: 1}] : [],
         componentContribution: {observed: valid, evidenceText: mixed ? clean(CONTRIBUTION) : valid ? m : ''},
         ambiguityPresent: false,
      }, m);
    },
    async (response, mainIdea) => {
      // Bounded semantic evidence, not a mocked validation or authorization.
      assert.equal(clean(mainIdea), clean(MAIN));
      const valid = [clean(CONTRIBUTION), clean(REVISION)].includes(clean(response));
      assert.ok(valid || clean(response) === INVALID, 'Unspecified semantic fixture');
      return {supportsMainIdea: valid, supportingRelationshipExpressed: valid,
          functionsAsEssentialDetail: valid, specificEnough: valid,
          introducesSeparateMainIdea: false, confidence: 1, source: 'testFixture'};
    },
    message => ({observationEstablished: true, resumeAcknowledgmentObserved: clean(message) === RESUME,
      substantiveFrameContentObserved: false, confidence: 1, source: 'testFixture'})
);

const types = {
    isAbout: 'strengthenReviseIsAbout', mainIdeas: 'strengthenCurrentMainIdea',
    details: 'strengthenCurrentEssentialDetail', soWhat: 'strengthenCurrentSoWhat',
};
function stateFor(component = 'details', previous = '') {
    const s = runtime.defaultState();
    s.interactionMode = 'strengthen';
    const assignment = 'I have to write a synthesis editorial on bullying in adolescance';
    Object.assign(s.frameMeta.assignmentContext, {
      valid: true, raw: assignment, understanding: assignment, confirmed: true, confidence: 'high',
      assignmentEvidenceLevel: 'substantive', assignmentCriteriaStatus: 'satisfied',
      assignmentContextStatus: 'established', assignmentDemandStatus: 'established', summaryReadinessStatus: 'ready',
    });
    Object.assign(s.assignmentReasoning, {task: 'synthesize', label: 'Synthesize', confidence: 1});
    Object.assign(s.strengthenContext, {
      targetComponent: component, keyTopic: TOPIC, isAbout: ABOUT,
      currentMainIdea: MAIN, supportingMainIdea: MAIN, currentEssentialDetail: previous,
      mainIdeas: [MAIN, 'The desire to fit in can influence behavior.'],
    });
    s.frame.keyTopic = TOPIC;
    s.frame.isAbout = ABOUT;
    s.pending = {type: types[component], index: 0, detailIndex: 0, captureMode: 'strengthen'};
    return s;
}

async function turn(s, message) {
    return runtime.updateStateFromStudent(s, message);
}
function assertPending(s, component = 'details') {
    assert.equal(s.interactionMode, 'strengthen');
    assert.equal(s.pending.type, types[component]);
    if (component === 'details') {
        assert.equal(s.pending.index, 0);
        assert.equal(s.pending.detailIndex, 0);
        assert.equal(s.pending.captureMode, 'strengthen');
    }
}
function assertAccepted(s, detail) {
    assert.equal(s.strengthenContext.currentEssentialDetail, expected(detail));
    assert.equal(s.frame.details[0][0], expected(detail));
    assert.equal(s.pending.type, 'strengthenComponentComplete');
    assert.equal(s.pending.completedWork, expected(detail));
    assert.equal(s.progressionAuthorization.authorized, true);
}
async function enter(component = 'details', previous = '') {
    let s = stateFor(component, previous);
    const stages = [];
    for (let i = 0; i < 5; i++) {
        s = await turn(s, STUCK);
        assertPending(s, component);
        stages.push(s.pending.progressiveSupportStage ?? null);
    }
    assert.deepEqual(stages, [null, 1, 2, 3, 3]);
    const active = runtime.getActiveGuidedConstructionContext(s);
    assert.equal(active.active, true);
    assert.equal(active.frameComponent, component);
    assert.equal(s.pending.guidedConstructionLocation.frameComponent, component);
    assert.equal(s.pending.guidedConstructionStep, 1);
    return s;
}
const cases = [
    ['SI-01 — mixed classroom contribution saved without help request', async () => {
        const s = await turn(stateFor(), MIXED);
        assertAccepted(s, CONTRIBUTION);
        assert.ok(!s.pending.completedWork.includes(HELP));
    }],
    ['SI-02 — rejected attempt stays in Strengthen', async () => {
      const s = await turn(stateFor(), INVALID);
      assertPending(s);
      assert.equal(s.strengthenContext.currentEssentialDetail, '');
      assert.equal(s.frame.details[0].length, 0);
      assert.equal(s.progressionAuthorization.authorized, false);
    }],
    ['SI-03 — rejected revision preserves accepted work; valid revision replaces it', async () => {
      let s = stateFor('details', expected(CONTRIBUTION));
      s.frame.parentItems = [MAIN];
      s.frame.details = [[expected(CONTRIBUTION)]];
      s.pending = {type: 'strengthenComponentComplete', component: 'details',
          completedWork: expected(CONTRIBUTION), revisePendingType: types.details};
      s = await turn(s, '2'); // actual pilot choice: strengthen further
      s = await turn(s, INVALID); // deliberate test insertion
      assertPending(s);
      assert.equal(s.strengthenContext.currentEssentialDetail, expected(CONTRIBUTION));
      assert.equal(s.frame.details[0][0], expected(CONTRIBUTION));
      assert.equal(s.progressionAuthorization.authorized, false);
      s = await turn(s, REVISION);
      assertAccepted(s, REVISION);
    }],
    ['SI-04 — repeated struggle stays on the chosen component', async () => {
      for (const component of Object.keys(types)) {
          await enter(component);
      }
    }],
    ['SI-05 — final Guided Construction support endpoint and same-location resumption', async () => {
      let s = await enter();
      // Targeted Step-3 state fixture: not a replay of Steps 1 and 2.
      s.pending.guidedConstructionStep = 3;
      const location = plain(s.pending.guidedConstructionLocation);
      const saved = plain(s.frame);
      const savedContext = plain(s.strengthenContext);
      s = await turn(s, STUCK);
      assert.equal(s.pending.guidedConstructionFinalRephraseUsed, true);
 assert.notEqual(runtime.buildGuidedConstructionAdditionalSupportEndpoint(s)?.endpointStatus, 'established');
      s = await turn(s, STUCK);
 assert.equal(runtime.buildGuidedConstructionAdditionalSupportEndpoint(s)?.endpointStatus, 'established');
      s = await turn(s, STUCK);
 assert.equal(runtime.buildGuidedConstructionAdditionalSupportEndpoint(s)?.endpointStatus, 'established');
      const mixed = runtime.resumeGuidedConstructionAdditionalSupportEndpoint(s, {
          observationEstablished: true, resumeAcknowledgmentObserved: true,
          substantiveFrameContentObserved: true,
      });
      assert.equal(mixed.resumed, false);
 assert.equal(runtime.buildGuidedConstructionAdditionalSupportEndpoint(s)?.endpointStatus, 'established');
      s = await turn(s, RESUME);
      assert.deepEqual(plain(s.pending.guidedConstructionLocation), location);
      assert.deepEqual(plain(runtime.buildGuidedConstructionInstructionalLocation(s)), location);
      assert.equal(s.pending.guidedConstructionStep, 3);
      assert.equal(s.pending.guidedConstructionFinalRephraseUsed, true);
 assert.notEqual(runtime.buildGuidedConstructionAdditionalSupportEndpoint(s)?.endpointStatus, 'established');
      assert.deepEqual(plain(s.frame), saved);
      assert.deepEqual(plain(s.strengthenContext), savedContext);
      assertPending(s);
    }],
    ['SI-06 — authorized classroom evidence exits Guided Construction', async () => {
      let s = await enter();
      s = await turn(s, REVISION);
      assertAccepted(s, REVISION);
      assert.equal(runtime.getActiveGuidedConstructionContext(s).active, false);
      assert.equal(s.pending.guidedConstructionStep, undefined);
    }],
];

// SI-07–10: scripted evidence-integrity fixtures (not classroom observations).
const samples = [
 ['isAbout', '1', 'How social media affects teen mental health.', 'How online interactions influence teen mental health.', 'isAbout'],
 ['mainIdeas', '2', 'Social media can increase anxiety and stress.', 'Social media can increase anxiety through social comparison.', 'currentMainIdea'],
 ['details', '3', 'Teens compare themselves to influencers, which can increase anxiety.', 'Teens compare their appearance to influencers, which can increase anxiety.', 'currentEssentialDetail'],
 ['soWhat', '4', 'Social media can affect how teenagers feel about themselves.', 'Teenagers should recognize how online comparisons affect their mental health.', 'currentSoWhat'],
];
for (const [i, [component, choice, initial, revision, key]] of samples.entries()) {
 cases.push([`SI-${String(i+7).padStart(2,'0')} — ${component} initial capture, rejection and revision`, async () => {
   const valid = response => [initial, revision].includes(clean(response));
   const evidence = (response, yes, no = []) => Object.fromEntries([...yes.map(k => [k, valid(response)]), ...no.map(k => [k, false]), ['confidence', 1], ['source', 'testFixture']]);
   vm.runInContext(`(fixtures) => {
     buildObservationReport = async (state, message) => fixtures.observe(message);
     getIsAboutSemanticEvidence = fixtures.ia;
     getMainIdeaSemanticEvidence = fixtures.mi;
     getEssentialDetailSemanticEvidence = fixtures.ed;
     getSoWhatSemanticEvidence = fixtures.sw;
   }`, context)({
     observe: message => runtime.sanitizeObservationReport({observations: [], componentContribution: {observed: valid(message), evidenceText: valid(message) ? message : ''}, ambiguityPresent: false}, message),
     ia: async r => evidence(r, ['semanticEquivalent']),
     mi: async r => evidence(r, ['connectedToKeyTopic','supportsIsAbout','functionsAsOrganizingIdea','supportableWithMultipleDetails'], ['functionsOnlyAsDetail']),
     ed: async r => evidence(r, ['supportsMainIdea','supportingRelationshipExpressed','functionsAsEssentialDetail','specificEnough'], ['introducesSeparateMainIdea']),
     sw: async r => evidence(r, ['anchoredToKeyTopic','traceableToCompletedFrame','supportedByCompletedFrame','communicatesMeaningfulUnderstanding','specificEnoughToUnderstand'], ['merelyRepeatsEarlierFrameContent']),
   });
   let s = stateFor(component);
   s.pending = {type:'strengthenComponentSelection'};
   s = await turn(s, choice);
   const topic = 'Social media';
   const about = samples[0][2];
   s = await turn(s, `Key Topic: ${topic}\nIs About: ${component === 'isAbout' ? INVALID : about}`);
   assert.equal(s.strengthenContext.keyTopic, topic);
   if (component !== 'isAbout') assert.equal(s.strengthenContext.isAbout, about);
   if (component === 'details') s = await turn(s, samples[1][2]);
   if (component === 'soWhat') s = await turn(s, samples[1][2] + '\nSocial media can affect self-esteem.');
   if (component !== 'isAbout') s = await turn(s, INVALID);
   const frameValue = () => component === 'mainIdeas' ? s.frame.parentItems[0] : component === 'details' ? s.frame.details[0]?.[0] : s.frame[component];
   assert.equal(s.strengthenContext[key] || '', '');
   assert.equal(frameValue() || '', '');
   assert.equal(s.progressionAuthorization.authorized, false);
   const accepted = value => {
     assert.equal(s.strengthenContext[key], value);
     assert.equal(frameValue(), value);
     assert.equal(s.pending.type, 'strengthenComponentComplete');
     assert.equal(s.pending.completedWork, value);
     assert.equal(s.progressionAuthorization.authorized, true);
   };
   s = await turn(s, initial); accepted(initial);
   s = await turn(s, '2');
   s = await turn(s, INVALID);
   assert.equal(s.strengthenContext[key], initial);
   assert.equal(frameValue(), initial);
   assert.equal(s.progressionAuthorization.authorized, false);
   assertPending(s, component);
   s = await turn(s, revision); accepted(revision);
 }]);
}

let passed = 0;
for (const [name, test] of cases) {
    try { unexpectedProviderCalls.length = 0; await test();
      assert.deepEqual(unexpectedProviderCalls, [], 'Unspecified AI provider calls'); passed++; console.log('PASS ' + name); }
    catch (error) { console.error('FAIL ' + name + '\n' + error.stack); }
}
console.log(`\nStrengthen integration: ${passed}/${cases.length} passed`);
if (passed !== cases.length) process.exitCode = 1;
