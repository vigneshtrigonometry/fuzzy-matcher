package com.vig.trig.fuzzy_matcher;


import org.apache.commons.codec.language.Metaphone;
import org.apache.commons.codec.language.Soundex;
import org.apache.commons.text.similarity.JaroWinklerSimilarity;
import org.apache.lucene.analysis.core.WhitespaceAnalyzer;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.StringField;
import org.apache.lucene.document.TextField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.Term;
import org.apache.lucene.search.*;
import org.apache.lucene.search.spell.LevenshteinDistance;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.MMapDirectory;

import java.io.Closeable;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.*;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.stream.Collectors;
import java.util.stream.Stream;

/**
 * Features in this Version
 *
 * Exact match → 100%
 * Fuzzy matches → Levenshtein + Jaro-Winkler
 * Phonetic matches → Metaphone + Soundex
 * Partial/edge matches → via TextField("content") + FuzzyQuery
 * Partitioned memory-mapped index → survives JVM restart
 * Concurrent search across partitions
 * Extensible → add more Scorer implementations easily
 * All scores as percentages (0–100%)
 *
 *
 */


// ---------------- Weighted Scorer Interface ----------------
interface Scorer {
    float score(String query, String target); // 0..1
    String name();
    float weight(); // weight 0..1
}

// ---------------- Implementations ----------------
class LevenshteinScorer implements Scorer {
    private final LevenshteinDistance ld = new LevenshteinDistance();
    @Override public float score(String query, String target) { return ld.getDistance(query, target); }
    @Override public String name() { return "Levenshtein"; }
    @Override public float weight() { return 0.4f; }
}

class JaroWinklerScorer implements Scorer {
    private final JaroWinklerSimilarity jws = new JaroWinklerSimilarity();
    @Override public float score(String query, String target) { return jws.apply(query, target).floatValue(); }
    @Override public String name() { return "Jaro-Winkler"; }
    @Override public float weight() { return 0.3f; }
}

class MetaphoneScorer implements Scorer {
    private final Metaphone metaphone = new Metaphone();
    @Override public float score(String query, String target) {
        return metaphone.encode(query).equals(metaphone.encode(target)) ? 1f : 0f;
    }
    @Override public String name() { return "Metaphone"; }
    @Override public float weight() { return 0.2f; }
}

class SoundexScorer implements Scorer {
    private final Soundex soundex = new Soundex();
    @Override public float score(String query, String target) {
        try { return soundex.encode(query).equals(soundex.encode(target)) ? 1f : 0f; }
        catch(Exception e){ return 0f; }
    }
    @Override public String name() { return "Soundex"; }
    @Override public float weight() { return 0.1f; }
}

// ---------------- Partitioned Fuzzy Matcher ----------------
public class PartitionedFuzzyMatcher implements Closeable {

    private final int maxPartitionSize;
    private final Path basePath;
    private final List<Directory> partitions = new ArrayList<>();
    private final List<IndexWriter> writers = new ArrayList<>();
    private final ExecutorService executor = Executors.newCachedThreadPool();

    private final List<Scorer> scorers = List.of(
            new LevenshteinScorer(),
            new JaroWinklerScorer(),
            new MetaphoneScorer(),
            new SoundexScorer()
    );

    private static final Set<String> TITLES = Set.of(
            "mr", "mrs", "miss", "ms", "dr", "prof", "sir", "madam", "lord", "lady"
    );
    private static final Set<String> SUFFIXES = Set.of(
            "jr", "sr", "ii", "iii", "iv", "phd", "md", "esq"
    );

    private PartitionedFuzzyMatcher(int maxPartitionSize, Path basePath) {
        this.maxPartitionSize = maxPartitionSize;
        this.basePath = basePath;
    }

    /** Idempotent open or create */
    public static PartitionedFuzzyMatcher openOrCreate(int maxPartitionSize, String baseDir) throws IOException {
        Path basePath = Paths.get(baseDir);
        Files.createDirectories(basePath);
        PartitionedFuzzyMatcher matcher = new PartitionedFuzzyMatcher(maxPartitionSize, basePath);

        try (Stream<Path> paths = Files.list(basePath)) {
            List<Path> partDirs = paths
                    .filter(p -> Files.isDirectory(p) && p.getFileName().toString().startsWith("index-part-"))
                    .sorted()
                    .collect(Collectors.toList());
            if (partDirs.isEmpty()) matcher.createPartition(0);
            else for (Path dir : partDirs) matcher.openPartition(dir);
        }
        return matcher;
    }

    private void createPartition(int index) throws IOException {
        Path partPath = basePath.resolve("index-part-" + index);
        Files.createDirectories(partPath);
        Directory dir = new MMapDirectory(partPath);
        IndexWriterConfig config = new IndexWriterConfig(new WhitespaceAnalyzer());
        IndexWriter writer = new IndexWriter(dir, config);
        partitions.add(dir);
        writers.add(writer);
    }

    private void openPartition(Path dirPath) throws IOException {
        Directory dir = new MMapDirectory(dirPath);
        partitions.add(dir);
        writers.add(new IndexWriter(dir, new IndexWriterConfig(new WhitespaceAnalyzer())));
    }

    /** Normalize names: lowercase, remove titles/suffixes/middle initials */
    private static String normalize(String name) {
        String norm = name.toLowerCase().replaceAll("\\.", "").trim();
        List<String> tokens = new ArrayList<>(Arrays.asList(norm.split("\\s+")));
        while (!tokens.isEmpty() && TITLES.contains(tokens.get(0))) tokens.remove(0);
        while (!tokens.isEmpty() && SUFFIXES.contains(tokens.get(tokens.size()-1))) tokens.remove(tokens.size()-1);
        tokens = tokens.stream().filter(t -> t.length() > 1).collect(Collectors.toList());
        return String.join(" ", tokens);
    }

    /** Add a new name */
    public synchronized void add(String id, String name) throws IOException {
        String norm = normalize(name);
        IndexWriter writer = writers.get(writers.size()-1);
        if (writer.getDocStats().numDocs >= maxPartitionSize) createPartition(writers.size());

        /**
         * Why TextField("content", norm, Field.Store.NO) works for searching
         *
         * TextField vs StringField:
         * TextField is analyzed and indexed, so Lucene can search it using queries like FuzzyQuery or TermQuery.
         * StringField is not analyzed and only supports exact matching.
         *
         * Field.Store.NO:
         * Means the field content is indexed for searching, but not stored for retrieval.
         * You cannot retrieve the original value from this field, only its indexed tokens.
         * This is why we also store raw and norm separately with Field.Store.YES so we can return them in results.
         *
         * FuzzyQuery only needs the indexed tokens:
         * Fuzzy search operates on terms in the index, not on stored content.
         * The search works even if Field.Store.NO, because Lucene reads terms from the index, not from stored fields.
         */
        Document doc = new Document();
        doc.add(new StringField("id", id, Field.Store.YES));
        doc.add(new StringField("raw", name, Field.Store.YES));
        doc.add(new StringField("norm", norm, Field.Store.YES));

        // Phonetic fields
        Metaphone metaphone = new Metaphone();
        Soundex soundex = new Soundex();
        doc.add(new StringField("phonetic_meta", metaphone.encode(norm), Field.Store.NO));
        doc.add(new StringField("phonetic_soundex", soundex.encode(norm), Field.Store.NO));

        // Content for fuzzy matches
        doc.add(new TextField("content", norm, Field.Store.NO));

        writer.addDocument(doc);
    }

    /** Search partitions concurrently */
    public List<MatchResult> search(String query, int topN, float minScore) throws Exception {
        String normQuery = normalize(query);
        List<Callable<List<MatchResult>>> tasks = new ArrayList<>();
        for (IndexWriter w : writers) tasks.add(() -> searchPartition(w, normQuery, topN, minScore));

        List<Future<List<MatchResult>>> futures = executor.invokeAll(tasks);
        List<MatchResult> allResults = new ArrayList<>();
        for (Future<List<MatchResult>> f : futures) allResults.addAll(f.get());

        // Deduplicate: keep best score (exact wins)
        Map<String, MatchResult> best = new HashMap<>();
        for (MatchResult r : allResults)
            best.merge(r.id(), r, (oldR, newR) -> newR.score() > oldR.score()? newR:oldR);

        return best.values().stream()
                .sorted(Comparator.comparingDouble(MatchResult::score).reversed())
                .limit(topN)
                .collect(Collectors.toList());
    }

    /** Search one partition with BooleanQuery + weighted scoring */
    private List<MatchResult> searchPartition(IndexWriter writer, String normQuery, int topN, float minScore) throws IOException {
        List<MatchResult> results = new ArrayList<>();

        try (DirectoryReader reader = DirectoryReader.open(writer)) {
            IndexSearcher searcher = new IndexSearcher(reader);

            // Exact match
            Query exact = new BoostQuery(new TermQuery(new Term("norm", normQuery)), 3f);

            // Fuzzy match
            Query fuzzy = new BoostQuery(new FuzzyQuery(new Term("content", normQuery)), 1.0f);

            // Phonetic matches
            Metaphone metaphone = new Metaphone();
            Soundex soundex = new Soundex();
            Query phoneticMeta = new BoostQuery(new TermQuery(new Term("phonetic_meta", metaphone.encode(normQuery))), 0.7f);
            Query phoneticSoundex = new BoostQuery(new TermQuery(new Term("phonetic_soundex", soundex.encode(normQuery))), 0.5f);

            // Combine queries
            BooleanQuery combined = new BooleanQuery.Builder()
                    .add(exact, BooleanClause.Occur.SHOULD)
                    .add(fuzzy, BooleanClause.Occur.SHOULD)
                    .add(phoneticMeta, BooleanClause.Occur.SHOULD)
                    .add(phoneticSoundex, BooleanClause.Occur.SHOULD)
                    .build();

            // Execute search
            TopDocs hits = searcher.search(combined, topN);

            for (ScoreDoc sd : hits.scoreDocs) {
                Document d = searcher.doc(sd.doc);
                String norm = d.get("norm");

                // Weighted scoring
                float totalScore = 0f, totalWeight = 0f;
                for (Scorer scorer : scorers) {
                    float s = scorer.score(normQuery, norm);
                    totalScore += s * scorer.weight();
                    totalWeight += scorer.weight();
                }
                float percentageScore = (totalWeight > 0 ? totalScore / totalWeight : 0f) * 100f;

                if (percentageScore >= minScore * 100f)
                    results.add(new MatchResult(d.get("id"), d.get("raw"), norm, percentageScore));
            }
        }

        return results;
    }

    public void close() throws IOException {
        for (IndexWriter w : writers) w.close();
        for (Directory d : partitions) d.close();
        executor.shutdown();
    }

    // ---------------- Example ----------------
    public static void main(String[] args) throws Exception {
        PartitionedFuzzyMatcher matcher = PartitionedFuzzyMatcher.openOrCreate(3, "./indexes");

        matcher.add("1", "Stephen Johnson");

        List<MatchResult> results = matcher.search("Steven Jonson", 5, 0.1f);
        results.forEach(r -> System.out.printf("ID=%s | Raw=%s | Norm=%s | Score=%.1f%%%n",
                r.id(), r.raw(), r.norm(), r.score()));

        matcher.close();
    }
}