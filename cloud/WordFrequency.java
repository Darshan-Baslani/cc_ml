import java.io.IOException;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

/**
 * WordFrequency is a MapReduce program that computes the frequency of actual 
 * words from a text file, cleaning up punctuation and enforcing case-insensitivity.
 */
public class WordFrequency {

    // Mapper class: cleans the tokens, converts to lowercase, and maps them
    public static class CleanWordMapper extends Mapper<Object, Text, Text, IntWritable> {
        private final static IntWritable one = new IntWritable(1);
        private Text word = new Text();

        @Override
        public void map(Object key, Text value, Context context) throws IOException, InterruptedException {
            // Split by whitespace
            String[] tokens = value.toString().split("\\s+");
            for (String token : tokens) {
                // Strip punctuation and numbers, keeping only alphabetic characters, and convert to lowercase
                String cleanToken = token.replaceAll("[^a-zA-Z]", "").toLowerCase();
                
                if (!cleanToken.isEmpty()) {
                    word.set(cleanToken);
                    context.write(word, one);
                }
            }
        }
    }

    // Reducer class: aggregates counts for each word
    public static class FrequencyReducer extends Reducer<Text, IntWritable, Text, IntWritable> {
        private IntWritable result = new IntWritable();

        @Override
        public void reduce(Text key, Iterable<IntWritable> values, Context context) throws IOException, InterruptedException {
            int sum = 0;
            for (IntWritable val : values) {
                sum += val.get();
            }
            result.set(sum);
            context.write(key, result);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 2) {
            System.err.println("Usage: WordFrequency <input path> <output path>");
            System.exit(-1);
        }

        Configuration conf = new Configuration();
        Job job = Job.getInstance(conf, "word frequency");
        
        job.setJarByClass(WordFrequency.class);
        job.setMapperClass(CleanWordMapper.class);
        job.setCombinerClass(FrequencyReducer.class); // Local aggregation
        job.setReducerClass(FrequencyReducer.class);
        
        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(IntWritable.class);
        
        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));
        
        System.exit(job.waitForCompletion(true) ? 0 : 1);
    }
}
